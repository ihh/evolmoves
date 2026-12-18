//! Mode-2 (dated time-tree) state: tree-prior kinds + defaults, tip-date / calibration specs, monophyly helpers, `Mode2State` + its wire/resume/overlay.
//!
//! Split out of the former monolithic `engine.rs` (pure code motion).

#[allow(unused_imports)]
use crate::engine::*;

// ============================================================================
// Mode-2 (dated time-tree) — FOUNDATION increment (task #29).
//
// TS ("--time-tree") holds three state slots (`ts/tree-state.ts`): `tree.nodeTimes`
// (node AGES, time-before-present), `tree.clockRates` (one rate per parent-edge,
// canonical `BranchKey`), `tree.root` (the explicit root). Branch length is DERIVED
// (never stored): `B_n = clockRate_n · (t_parent − t_n)` (`deriveBranchLengths`,
// `tree-state.ts:154`). The Felsenstein/indel likelihood reads `history.branchLength`
// directly, so every Mode-2 move re-derives it from the proposed times/rates.
//
// This increment ports: the state + derivation, the DEFAULT tree prior (constant-Ne
// coalescent + Ne-Gibbs, `ts/timetree/coalescent.ts`), the STRICT clock lognormal
// prior (`ts/timetree/clocks.ts`), and the core dated moves nodeHeightSlide /
// timesScaling / rootHeightSlide / upDown(strict) (`ts/timetree/moves.ts`). Bundled
// into ONE `mode2_json` wasm arg (empty ⇒ Mode-1, byte-identical); future increments
// (other tree priors, UCLN, timeValidSlide, tip-dating, calibration) EXTEND the JSON,
// not the positional args. DEFERRED per the spec: those + the 10 other tree priors.
// ============================================================================

/// Which dated tree prior the Mode-2 chain runs under.  The DISPATCH DISCRIMINANT of the
/// tree-prior seam: `mode2_log_prior`'s density term and the leading tree-prior param-op
/// (priorTerms[0]) both switch on it, while the node-time / clock-rate moves (nodeHeightSlide
/// … clockRateSwap) are SHARED across every dated prior.  Adding a prior = one enum variant +
/// one arm in `tree_prior_log_density` / `tree_prior_op_weight` / `push_tree_prior_ops` (+ its
/// flat wire params + its param-op run_move arm).  Default = Coalescent ⇒ wires that omit the
/// field are byte-identical to the pre-seam engine.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TreePriorKind {
    #[default]
    Coalescent,
    /// Yule pure-birth diversification prior (`ts/timetree/yule.ts`, `\secref{yuleprior}`).
    Yule,
    /// Exponential-growth coalescent (`ts/timetree/growth-coalescent.ts`, `\secref{growthcoalescent}`):
    /// `Ne(t) = Ne0·e^{−g·t}`.
    GrowthExp,
    /// Logistic-growth coalescent (`ts/timetree/growth-coalescent.ts`): `Ne(t) = K/(1 + q·e^{−g·t})`,
    /// `q = (K − N0)/N0`.
    GrowthLogistic,
    /// Constant-rate birth-death (`ts/timetree/birth-death.ts`, `\secref{bdpriors}`): reparam net
    /// diversification `d = λ − μ`, turnover `ε = μ/λ`.
    BirthDeath,
    /// Fossilised birth-death, serially-sampled, removal r=1 (`ts/timetree/fbd.ts`, `\secref{fbd}`):
    /// crBD (shared d/ε) + serial sampling rate ψ; dated (serial) tips at age>0.
    Fbd,
    /// Birth-death skyline (`ts/timetree/bdsky.ts`, `\secref{bdsky}`): piecewise-constant per-interval
    /// R_e over L intervals; shared δ (becoming-uninfectious), s (sampling proportion), ρ; serial epidemic.
    Bdsky,
    /// Birth-death SIR (`ts/timetree/bdsir.ts`, `\secref{bdsir}`): the skyline with per-interval R_e
    /// PINNED by a deterministic SIR RK4 solve; free scalars R_0, δ, s, N (I0=1 fixed).
    Bdsir,
    /// PhyDyn (`ts/timetree/phydyn.ts`, `\secref{phydyn}`): the SIR COALESCENT (Volz) — a deterministic
    /// SIR pins Ne(age)=N·I/(2β·S); δ≡γ PURE RECOVERY (no ψ, no sampling s); origin SAMPLED above the root.
    Phydyn,
    /// EpiInf (`ts/timetree/epiinf.ts`, `\secref{epiinf}`): the exact stochastic-epidemic tree density
    /// (Vaughan et al. 2019); v1 = the LINEAR BD-sampling limit = serial-BD density from a NUMERICAL RK4
    /// of the master-equation ODEs (E, logQ). Scalar R_e (LogNormal), δ (Exp), s (Uniform); ρ default 0.
    Epiinf,
    /// BDMM (`ts/timetree/bdmm.ts`, `\secref{bdmm}`): multi-type / structured birth-death-migration —
    /// per-type R_e skyline + shared δ/s + FORWARD migration matrix (+ optional sampled origin-freq π),
    /// via a coupled E-system + per-lineage g-propagator RK4. Leaf types carried across the wasm boundary.
    Bdmm,
    /// MASCO / MASCOT structured coalescent (`ts/phylogeo/mascot.ts`, `\secref{masco}`): lineages carry a
    /// discrete DEME; per-deme Ne (constant or skyline) + BACKWARD migration generator; the first-order
    /// approximation propagates a per-lineage deme-PROBABILITY vector through `exp(Gᵀ·dt)` (the shared Padé
    /// expm). K=1 ⇒ Kingman coalescent. Leaf demes carried across the wasm boundary.
    Masco,
    /// SEIR-PhyDyn structured-SIR coalescent (`ts/timetree/seir-phydyn.ts`, `\secref{seirphydyn}`): the
    /// multi-deme generalisation of PhyDyn — INDEPENDENT per-deme SIR epidemics pin each deme's
    /// `Ne_k(t)=N_k·I_k/(2 β_k S_k)`; the genealogy is the MASCO structured coalescent (per-lineage deme-prob
    /// through `exp(Gᵀ·dt)`) with that per-deme time-varying Ne + a total-prevalence feasibility guard. K=1 ⇒
    /// PhyDyn (to integration precision); constant Ne ⇒ MASCO. Sampled: R0-vec/γ/origin/migration[/N].
    Seir,
}

/// serde default for `bdsir_substeps`: −1 ⇒ None (TS `undefined` ⇒ `20·L`); any ≥0 ⇒ Some(v).  A plain
/// `#[serde(default)]` would give 0, mapping "omitted" → `max(200,0)=200` (wrong for L>10) — the sentinel canary.
pub(crate) fn bdsir_substeps_default() -> i64 {
    -1
}

/// serde defaults for the dated-topology moves: slideReach ?? Infinity, pendantTries ?? 4 (mcmc-runner.ts).
pub(crate) fn timevalid_reach_default() -> f64 {
    f64::INFINITY
}
pub(crate) fn timevalid_tries_default() -> usize {
    4
}
/// serde default for `fbd_removal_prob`: r=1 (Gavryushkina removal FBD; a bare `#[serde(default)]` = 0.0
/// = all-SA = wrong).  At r=1 the density routes through `fbd_log_density` (byte-identical Inc 7).
pub(crate) fn fbd_removal_prob_default() -> f64 {
    1.0
}

/// serde default for `mascot_nsub`: 16 no-coalescence integral sub-steps (matches `mascotTerm`'s default).
/// A bare `#[serde(default)]` = 0 would collapse the integral ⇒ silent ~1e-11 canary; wire it explicitly.
pub(crate) fn mascot_nsub_default() -> usize {
    16
}
/// serde default for the MASCO NeSlide/migSlide step sizes (matches `mascotTerm`'s 0.4).
pub(crate) fn mascot_sigma_default() -> f64 {
    0.4
}
/// serde default for the MASCO Ne/migration prior rates (matches `mascotTerm`'s `?? 1`).
pub(crate) fn mascot_rate_default() -> f64 {
    1.0
}

/// serde default for `phydyn_substeps`: −1 ⇒ None ⇒ `phydyn_substeps_for` (TS `undefined` ⇒ `subStepsFor`).
pub(crate) fn phydyn_substeps_default() -> i64 {
    -1
}

// SEIR-PhyDyn serde defaults (ts/timetree/seir-phydyn.ts SeirPhydynOpts) — the gate passes these
// explicitly (resolved off the TS term); the defaults match TS for an omitted field.
pub(crate) fn seir_substeps_default() -> i64 { -1 } // −1 ⇒ seir_sir_substeps (TS `undefined`)
pub(crate) fn seir_initial_sigma_default() -> f64 { 0.3 } // R0/γ/origin/N slide σ (TS initialSigma)
pub(crate) fn seir_r0_logmean_default() -> f64 { 2.0_f64.dln() } // TS r0PriorLogMean = Util.log(2); #133 TRAP 2: dln (fdlibm both targets), not bare ln (native-vs-wasm discipline)
pub(crate) fn seir_r0_logsd_default() -> f64 { 0.5 } // TS r0PriorLogSd
pub(crate) fn seir_i0_default() -> f64 { 1.0 }

/// A leaf-age prior family (AGE units) — port of `ts/timetree/tip-dates.ts LeafAgePriorFamily`.
#[derive(Clone, Copy)]
pub enum LeafAgeFamily {
    Uniform { lo: f64, hi: f64 },
    Normal { mean: f64, sd: f64 },
}

/// A per-tip uncertainty declaration (resident): the uncertain leaf + its age prior.
#[derive(Clone, Copy)]
pub struct TipDateSpec {
    pub node: Node,
    pub family: LeafAgeFamily,
}

/// Wire form of a tip-date spec (flat: `kind` selects the family; unused fields default).
#[derive(Clone, serde::Deserialize)]
pub struct TipDateSpecWire {
    pub node: Node,
    pub kind: String, // "uniform" | "normal"
    #[serde(default)]
    pub lo: f64,
    #[serde(default)]
    pub hi: f64,
    #[serde(default)]
    pub mean: f64,
    #[serde(default)]
    pub sd: f64,
}

/// Port of `leafAgeLogDensity`: uniform `−ln(hi−lo)` on `[lo,hi]` (−∞ outside / degenerate);
/// normal Gaussian log-pdf (−∞ if sd≤0).  The `ln(2π)` is computed as `(2π).dln()` = libm::log(2π),
/// bit-identical to TS's module const `LOG_2PI = Util.log(2·Math.PI)`.
pub(crate) fn leaf_age_log_density(family: &LeafAgeFamily, age: f64) -> f64 {
    if !age.is_finite() {
        return f64::NEG_INFINITY;
    }
    match *family {
        LeafAgeFamily::Uniform { lo, hi } => {
            if !(hi > lo) {
                return f64::NEG_INFINITY;
            }
            if age < lo || age > hi {
                return f64::NEG_INFINITY;
            }
            -(hi - lo).dln()
        }
        LeafAgeFamily::Normal { mean, sd } => {
            if !(sd > 0.0) {
                return f64::NEG_INFINITY;
            }
            let log_2pi = (2.0 * std::f64::consts::PI).dln();
            let z = (age - mean) / sd;
            -0.5 * log_2pi - sd.dln() - 0.5 * z * z
        }
    }
}

/// Port of `leafAgeFamilyScale`: the RW window base (uniform half-width; normal 2σ).
pub(crate) fn leaf_age_family_scale(family: &LeafAgeFamily) -> f64 {
    match *family {
        LeafAgeFamily::Uniform { lo, hi } => (hi - lo) / 2.0,
        LeafAgeFamily::Normal { mean: _, sd } => 2.0 * sd,
    }
}

/// A node-age calibration family (`ts/timetree/calibration.ts CalibrationFamily`).
#[derive(Clone, Copy)]
pub enum CalibrationFamily {
    Lognormal { log_mean: f64, log_sd: f64 },
    Exponential { mean: f64 },
    Gamma { shape: f64, rate: f64 },
    Uniform { width: f64 },
    Normal { mean: f64, sd: f64 },
}

/// A resident node-age calibration: the taxon set (its MRCA is scored), the hard-minimum offset, family.
#[derive(Clone)]
pub struct CalibrationSpec {
    pub taxa: Vec<Node>,
    pub offset: f64,
    pub family: CalibrationFamily,
    /// Heled-Drummond correction (`--calibrate-correction`): subtract the coalescent's own marginal on
    /// t_MRCA.  false ⇒ naive (density alone).  Only valid under the constant coalescent (fixed Ne).
    pub hd_correction: bool,
    /// Which marginal: true ⇒ root partial-fraction hypoexponential (S = all leaves); false ⇒ the
    /// monophyly-conditioned clade DP.  Stored EXPLICITLY (the two agree only to ~d=9, NOT bit-for-bit —
    /// mirrors TS's taxa-set-equality check, NOT inferred from m==n).
    pub is_root: bool,
}

/// Flat wire form of a calibration (kind selects the family; unused fields default).
#[derive(Clone, serde::Deserialize)]
pub struct CalibrationSpecWire {
    pub taxa: Vec<Node>,
    #[serde(default)]
    pub offset: f64,
    pub kind: String, // "lognormal" | "exponential" | "gamma" | "uniform" | "normal"
    #[serde(default)]
    pub log_mean: f64,
    #[serde(default)]
    pub log_sd: f64,
    #[serde(default)]
    pub mean: f64,
    #[serde(default)]
    pub sd: f64,
    #[serde(default)]
    pub shape: f64,
    #[serde(default)]
    pub rate: f64,
    #[serde(default)]
    pub width: f64,
    #[serde(default)]
    pub hd_correction: bool,
    #[serde(default)]
    pub is_root: bool,
}

/// Port of `ts/timetree/calibration.ts logGamma` — its OWN Lanczos copy, which differs from
/// `ts/substmodels/gamma.ts` (and thus `gamma::log_gamma`) by ONE f64 op: `t = x + 7.5` (a single add)
/// vs `z + g + 0.5` (two adds).  Bit-identical to `gamma::log_gamma` at power-of-two-friendly shapes,
/// but ≤1 ULP different otherwise — so the gamma CALIBRATION family MUST use this form, not
/// `gamma::log_gamma`, to be bit-identical to `calibrationLogDensity`.  (The divergence cancels in the
/// chain — `logΓ(shape)` is a shape-only constant — but a faithful port matches the fn exactly.)
pub(crate) fn calibration_log_gamma(x: f64) -> f64 {
    const C: [f64; 9] = [
        0.999_999_999_999_809_93,
        676.520_368_121_885_1,
        -1259.139_216_722_402_8,
        771.323_428_777_653_13,
        -176.615_029_162_140_59,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_571_6e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        return (std::f64::consts::PI / (std::f64::consts::PI * x).dsin()).dln() - calibration_log_gamma(1.0 - x);
    }
    let x = x - 1.0;
    let mut a = C[0];
    let t = x + 7.5; // ← calibration.ts's single-add form (the whole point of this copy)
    for i in 1..9 {
        a += C[i] / (x + i as f64);
    }
    0.5 * (2.0 * std::f64::consts::PI).dln() + (x + 0.5) * t.dln() - t + a.dln()
}

/// Port of `calibrationLogDensity` (`\eqref{eq:nodeagecalibration}`): normal scores the age directly
/// (offset absorbed into the mean); every other family shifts the base onto `y = age − offset ≥ 0`
/// (below offset ⇒ −∞).  ln2π = (2π).dln(); gamma reuses the shared Lanczos `gamma::log_gamma`.
pub(crate) fn calibration_log_density(age: f64, offset: f64, family: &CalibrationFamily) -> f64 {
    if let CalibrationFamily::Normal { mean, sd } = *family {
        let log_2pi = (2.0 * std::f64::consts::PI).dln();
        let z = (age - mean) / sd;
        return -0.5 * log_2pi - sd.dln() - 0.5 * z * z;
    }
    let y = age - offset;
    match *family {
        CalibrationFamily::Lognormal { log_mean, log_sd } => {
            if !(y > 0.0) {
                return f64::NEG_INFINITY;
            }
            let log_2pi = (2.0 * std::f64::consts::PI).dln();
            let z = (y.dln() - log_mean) / log_sd;
            -0.5 * log_2pi - y.dln() - log_sd.dln() - 0.5 * z * z
        }
        CalibrationFamily::Exponential { mean } => {
            if !(y >= 0.0) {
                return f64::NEG_INFINITY;
            }
            -mean.dln() - y / mean
        }
        CalibrationFamily::Gamma { shape, rate } => {
            if !(y > 0.0) {
                return f64::NEG_INFINITY;
            }
            shape * rate.dln() - calibration_log_gamma(shape) + (shape - 1.0) * y.dln() - rate * y
        }
        CalibrationFamily::Uniform { width } => {
            if !(y >= 0.0) || !(y <= width) {
                return f64::NEG_INFINITY;
            }
            -width.dln()
        }
        CalibrationFamily::Normal { .. } => unreachable!("normal handled above"),
    }
}

/// Port of `coalescentInternalAgeMarginalLogDensity` (ts/timetree/coalescent.ts) — the constant-Ne
/// Kingman TMRCA marginal of a `clade_size`-tip contemporaneous coalescent = Σ_{k=2..clade_size} Exp(λ_k),
/// λ_k = k(k−1)/(2Ne) (all distinct ⇒ hypoexponential, distinct-rate partial-fraction mixture).  The
/// Heled-Drummond correction's own marginal.  det-math; EXACT f64 order preserved (canary — see comments).
pub(crate) fn coalescent_internal_age_marginal_log_density(clade_size: u32, ne: f64, age: f64) -> f64 {
    // NaN-safe guards (mirror `!(x>0)`).
    if !(ne > 0.0) || !ne.is_finite() {
        return f64::NEG_INFINITY;
    }
    if !age.is_finite() || age < 0.0 {
        return f64::NEG_INFINITY;
    }
    // ⚠ `clade_size ≥ 2` was a COMMENTED construction invariant ("TS throws"). Now checked: an
    // unchecked invariant is one a future caller can violate, and the loop below simply produces an
    // EMPTY rate list at `clade_size < 2`, which is a silent wrong answer rather than a refusal.
    if clade_size < 2 {
        return f64::NEG_INFINITY;
    }
    // lam[k−2] = (k*(k−1))/(2*Ne), k ASCENDING 2..=clade_size; numerator k*(k−1) first, denom 2*Ne first,
    // ONE division (NOT (k*(k−1)/2)/Ne).  lam[0] = λ_2 = 1/Ne = the smallest rate.
    let mut lam: Vec<f64> = Vec::new();
    for k in 2..=clade_size {
        lam.push(((k as f64) * ((k - 1) as f64)) / (2.0 * ne));
    }
    let lam_min = lam[0];
    let mut sum = 0.0f64;
    for k in 0..lam.len() {
        // Ck = ∏_{j≠k} lam[j]/(lam[j]−lam[k]): subtraction first, division, left-to-right accumulate.
        let mut ck = 1.0f64;
        for j in 0..lam.len() {
            if j != k {
                ck *= lam[j] / (lam[j] - lam[k]);
            }
        }
        // addend = (Ck·lam[k])·exp(−(lam[k]−lamMin)·age); JS left-to-right (Ck·lam[k] first).
        sum += (ck * lam[k]) * (-(lam[k] - lam_min) * age).dexp();
    }
    if !(sum > 0.0) {
        return f64::NEG_INFINITY;
    }
    -lam_min * age + sum.dln()
}

/// Port of `coalescentRootAgeMarginalLogDensity` — a THIN DELEGATE to the internal core with cladeSize=N
/// (bit-identical to the internal marginal at cladeSize=N; only the error-message string differs in TS).
pub(crate) fn coalescent_root_age_marginal_log_density(n: u32, ne: f64, age: f64) -> f64 {
    coalescent_internal_age_marginal_log_density(n, ne, age)
}

/// Insertion-ordered coefficient accumulate — replicates JS `Map.set(c,(get(c)??0)+v)` EXACTLY: a new key
/// APPENDS (preserving first-insertion order), an existing key updates in place.  A `Vec` (not HashMap /
/// BTreeMap) is REQUIRED — the DP coeffs alternate sign, so the summation order is bit-identity-critical.
pub(crate) fn hd_coeff_add(coeffs: &mut Vec<(i64, f64)>, c: i64, v: f64) {
    if let Some(e) = coeffs.iter_mut().find(|(k, _)| *k == c) {
        e.1 += v;
    } else {
        coeffs.push((c, v));
    }
}

/// The (a,b) DP of `coalescentMonophyleticCladeAgeMarginalLogDensity`: returns φ_sub^{(a,b)} coeffs
/// {C(k,2) → A} (τ=t/Ne units), memoised.  IN-IN (rii=C(a,2)) phase FIRST, then OUT-OUT (roo=C(b,2), b≥2)
/// — the exact insertion + accumulation order of the TS `recurse`.  In-out is the absorbing FAIL (never
/// added) ⇒ φ_sub is defective (integrates to P_mono ≤ 1).
pub(crate) fn hd_clade_recurse(a: u32, b: u32, memo: &mut FxHashMap<(u32, u32), Vec<(i64, f64)>>) -> Vec<(i64, f64)> {
    if let Some(hit) = memo.get(&(a, b)) {
        return hit.clone();
    }
    let ab = (a + b) as i64;
    let cc = (ab * (ab - 1)) / 2; // binom2(a+b) = C, the total pairwise-coalescence rate index
    let mut result: Vec<(i64, f64)> = Vec::new();
    let rii = (a as i64) * (a as i64 - 1) / 2; // binom2(a)
    if a == 2 {
        hd_coeff_add(&mut result, cc, rii as f64);
    } else {
        let child = hd_clade_recurse(a - 1, b, memo);
        for &(c, a_coef) in &child {
            let al = (cc - c) as f64;
            let t = (rii as f64 * a_coef) / al;
            hd_coeff_add(&mut result, c, t);
            hd_coeff_add(&mut result, cc, -t);
        }
    }
    let roo = (b as i64) * (b as i64 - 1) / 2; // binom2(b)
    if roo > 0 {
        let child = hd_clade_recurse(a, b - 1, memo);
        for &(c, a_coef) in &child {
            let al = (cc - c) as f64;
            let t = (roo as f64 * a_coef) / al;
            hd_coeff_add(&mut result, c, t);
            hd_coeff_add(&mut result, cc, -t);
        }
    }
    memo.insert((a, b), result.clone());
    result
}

/// Port of `coalescentMonophyleticCladeAgeMarginalLogDensity(n, m, Ne, age)` — the EXACT
/// monophyly-conditioned clade-MRCA age marginal (the (a,b) DP; \eqref{eq:coalmonoclademarginal}).
/// `2 ≤ m ≤ n` is a construction invariant (TS throws).  det-math; sums in coeff insertion order.
pub(crate) fn coalescent_monophyletic_clade_age_marginal_log_density(n: u32, m: u32, ne: f64, age: f64) -> f64 {
    if !(ne > 0.0) || !ne.is_finite() {
        return f64::NEG_INFINITY;
    }
    if !age.is_finite() || age < 0.0 {
        return f64::NEG_INFINITY;
    }
    // ⛔ **ARITY: 2 ≤ m ≤ n. Guarded EXPLICITLY, because `n - m` below is `u32` subtraction and the
    //    two build profiles disagreed about it.**
    //
    // ✔ MEASURED 2026-11-30 at (n=2, m=3): the RELEASE build wrapped to 4294967295 and returned
    // `-inf`; the DEBUG build PANICKED with *"attempt to subtract with overflow"* at this line. That
    // release answer was accidentally the right one, and the divergence is the documented hazard —
    // `BuildInfo` records `debug_assertions` precisely because the two profiles are not equivalent,
    // and this file's golden tier is minted under release.
    //
    // ⚠ The reference THROWS here (`/2≤m≤n/`); `-∞` is this function's own idiom for out-of-support
    // (every guard above it returns `-∞`), so the local contract is preserved and only the signalling
    // differs — stated rather than silently chosen.
    if m < 2 || n < m {
        return f64::NEG_INFINITY;
    }
    let mut memo: FxHashMap<(u32, u32), Vec<(i64, f64)>> = FxHashMap::default();
    let coeffs = hd_clade_recurse(m, n - m, &mut memo);
    // P_mono = Σ A/c (in coeff insertion order); the Ne factors cancel so this is in τ-units.
    let mut p_mono = 0.0f64;
    for &(c, a_coef) in &coeffs {
        p_mono += a_coef / (c as f64);
    }
    if !(p_mono > 0.0) {
        return f64::NEG_INFINITY;
    }
    let tau = age / ne;
    let mut c_min = i64::MAX;
    for &(c, _) in &coeffs {
        if c < c_min {
            c_min = c;
        }
    }
    let mut inner = 0.0f64;
    for &(c, a_coef) in &coeffs {
        inner += a_coef * (-((c - c_min) as f64) * tau).dexp();
    }
    if !(inner > 0.0) {
        return f64::NEG_INFINITY;
    }
    // −ln Ne (the t↦τ Jacobian) − cMin·τ + ln(inner) − ln(P_mono); left-assoc, matching TS.
    -ne.dln() - (c_min as f64) * tau + inner.dln() - p_mono.dln()
}

/// Collect the leaf-descendants (degree ≤ 1) of `node` in the directed topology into `out`.
pub(crate) fn subtree_leaves_into(node: Node, dir: &Directed, tree: &Tree, out: &mut FxHashSet<Node>) {
    match dir.children.get(&node) {
        Some(kids) if !kids.is_empty() => {
            for &c in kids {
                subtree_leaves_into(c, dir, tree, out);
            }
        }
        _ => {
            if degree(node, tree) <= 1 {
                out.insert(node);
            }
        }
    }
}

/// Port of `mrca(S, T, root)`: climb from `taxa[0]` via parent until the subtree covers all taxa.
/// The MRCA is start-independent, so `taxa[0]` (vs TS's Set-first element) gives the SAME node.
pub(crate) fn mrca_of(taxa: &[Node], dir: &Directed) -> Node {
    let mut node = taxa[0];
    loop {
        let mut sub = FxHashSet::default();
        // Whole subtree node-set (not just leaves) — the taxa are leaves, but a general Descendants ⊇ S check.
        collect_subtree_nodes(node, dir, &mut sub);
        if taxa.iter().all(|t| sub.contains(t)) {
            return node;
        }
        match dir.parent.get(&node) {
            Some(&p) => node = p,
            None => return node, // reached the root
        }
    }
}

pub(crate) fn collect_subtree_nodes(node: Node, dir: &Directed, out: &mut FxHashSet<Node>) {
    out.insert(node);
    if let Some(kids) = dir.children.get(&node) {
        for &c in kids {
            collect_subtree_nodes(c, dir, out);
        }
    }
}

/// Port of `isMonophyletic(S, T, root)`: the MRCA's leaf-descendant set equals `taxa` exactly.
pub fn is_monophyletic_clade(taxa: &[Node], dir: &Directed, tree: &Tree) -> bool {
    if taxa.is_empty() {
        return true;
    }
    let m = mrca_of(taxa, dir);
    let mut leaves = FxHashSet::default();
    subtree_leaves_into(m, dir, tree, &mut leaves);
    if leaves.len() != taxa.len() {
        return false;
    }
    taxa.iter().all(|t| leaves.contains(t))
}

/// Port of `prunedLeafSet(x, anc, tree)` (ts/timetree/monophyly.ts): the leaves of the subtree rooted at
/// `x` when the branch `(anc, x)` is cut (x's side) — BFS from `x` not crossing back to `anc`, collecting
/// degree-1 nodes.  Used for the Inc 17 monophyly candidate filter (the pruned subtree's leaf set).
pub(crate) fn pruned_leaf_set(x: Node, anc: Node, tree: &Tree) -> FxHashSet<Node> {
    let mut out = FxHashSet::default();
    let mut seen = FxHashSet::default();
    seen.insert(anc); // the frontier never crosses to the ancestor side
    seen.insert(x);
    let mut stack = vec![x];
    while let Some(v) = stack.pop() {
        if degree(v, tree) == 1 {
            out.insert(v);
        }
        for nb in neighbours_of(v, tree) {
            if seen.insert(nb) {
                stack.push(nb);
            }
        }
    }
    out
}

/// Port of `graftKeepsClades` (ts/timetree/monophyly.ts): would grafting the pruned subtree (root `x`,
/// leaf set `x_leaves`) onto candidate edge `(l,n)` of `contracted` keep EVERY required clade monophyletic?
/// Builds the collapsed candidate tree (split `(l,n)` with a fresh node `j = maxId+1`, attach `x` as a
/// degree-1 super-leaf) + tests each clade with `x`'s members collapsed to the single node `x`.  `C ⊆ X`
/// ⇒ preserved inside the moved subtree (feasible); else test whether `C` is reconstituted as a clade.
/// Empty clades ⇒ true.  Extension I: applied SYMMETRICALLY to fwd+rev candidate sets ⇒ DB-preserving.
pub(crate) fn graft_keeps_clades(contracted: &Tree, root: Node, x: Node, x_leaves: &FxHashSet<Node>, l: Node, n: Node, clades: &[Vec<Node>]) -> bool {
    if clades.is_empty() {
        return true;
    }
    let mut max_id = x;
    for nd in get_tree_nodes(contracted) {
        if nd > max_id {
            max_id = nd;
        }
    }
    let j = max_id + 1;
    let mut cand: Tree = contracted.clone();
    cand.remove(&make_branch_key(l, n));
    cand.insert(make_branch_key(l, j));
    cand.insert(make_branch_key(j, n));
    cand.insert(make_branch_key(j, x)); // x is a degree-1 super-leaf in `cand`
    let dir = directed_topology(&cand, root);
    for c in clades {
        let mut any_in_x = false;
        let mut all_in_x = true;
        let mut collapsed: Vec<Node> = Vec::new();
        for &m in c {
            if x_leaves.contains(&m) {
                any_in_x = true;
            } else {
                collapsed.push(m);
                all_in_x = false;
            }
        }
        if all_in_x {
            continue; // C ⊆ X: preserved inside the moved subtree ⇒ feasible
        }
        if any_in_x {
            collapsed.push(x); // X ⊂ C: x stands in for C's pruned members
        }
        if !is_monophyletic_clade(&collapsed, &dir, &cand) {
            return false;
        }
    }
    true
}

/// Wire form of the Mode-2 config + initial state (JSON across the wasm boundary).
#[derive(Clone, serde::Deserialize)]
pub struct Mode2Wire {
    pub root: Node,
    /// Which dated tree prior (default Coalescent ⇒ byte-identical to the pre-seam wire).
    #[serde(default)]
    pub tree_prior_kind: TreePriorKind,
    /// (node, age) — leaves at 0 unless tip-dated; root oldest.
    pub node_times: Vec<(Node, f64)>,
    /// (a, b, rate) — one per parent-edge; keyed canonical.
    pub clock_rates: Vec<(Node, Node, f64)>,
    /// Coalescent effective size (resident; resampled by neGibbs when sample_ne).
    pub ne: f64,
    /// true ⇒ constantCoalescentTerm (sampled Ne, + neHyperLogPrior + the neGibbs op);
    /// false ⇒ constantCoalescentTermFixedNe (no Ne prior, no neGibbs op).
    pub sample_ne: bool,
    /// `1/Ne ~ Exp(ne_hyper_rate)` hyperprior rate (used only when sample_ne).
    pub ne_hyper_rate: f64,
    /// Strict clock lognormal(M, σ) on the single shared rate ρ.
    pub clock_log_mean: f64,
    pub clock_log_sd: f64,
    /// Per-move selection weights (0 ⇒ that term-op is absent from the pool).
    pub w_node_height: f64,
    pub w_times_scaling: f64,
    pub w_root_height: f64,
    pub w_up_down: f64,
    pub w_ne_gibbs: f64,
    /// logScaleBound D for timesScaling / rootHeightSlide (the timeTreeMovesTerm opts).
    pub time_log_scale_bound: f64,
    /// logScaleBound D for upDown (the timeTreeRateMovesTerm opts).
    pub ud_log_scale_bound: f64,
    /// true ⇒ UCLN relaxed clock (per-branch i.i.d. lognormal rates; the clock prior sums per-branch,
    /// upDown κ↓=nRates, + clockRateSlide/Swap moves).  false ⇒ strict clock (one shared rate; κ↓=1).
    #[serde(default)]
    pub ucln: bool,
    /// logScaleBound D for clockRateSlide (the timeTreeRateMovesTerm opts; UCLN only).
    #[serde(default)]
    pub clock_rate_log_scale_bound: f64,
    /// clockRateSlide / clockRateSwap selection weights (UCLN only; 0 ⇒ absent).
    #[serde(default)]
    pub w_clock_rate_slide: f64,
    #[serde(default)]
    pub w_clock_rate_swap: f64,
    // --- Yule tree prior (tree_prior_kind = "yule"); flat params, read only by the Yule arm. ---
    /// Resident birth rate λ (resampled by yule.lambdaGibbs when sample_yule_lambda).
    #[serde(default)]
    pub yule_lambda: f64,
    /// true ⇒ yuleTerm (sampled λ + λ~Exp hyperprior + the lambdaGibbs op); false ⇒ fixed λ.
    #[serde(default)]
    pub sample_yule_lambda: bool,
    /// `λ ~ Exp(yule_lambda_prior_rate)` hyperprior rate (also the Erlang-Gibbs prior rate).
    #[serde(default)]
    pub yule_lambda_prior_rate: f64,
    /// `t_root ~ Exp(yule_root_age_prior_rate)` root-age hyperprior rate (fixes the height scale).
    #[serde(default)]
    pub yule_root_age_prior_rate: f64,
    /// yule.lambdaGibbs selection weight (0 ⇒ absent from the pool).
    #[serde(default)]
    pub w_yule_lambda_gibbs: f64,
    // --- Exponential-growth coalescent (tree_prior_kind = "growth_exp"); flat params. ---
    /// Resident present size Ne0 (resampled by growth.Ne0Gibbs).
    #[serde(default)]
    pub growth_ne0: f64,
    /// Resident SIGNED growth rate g (resampled by growth.growthRateSlide).  SHARED with the
    /// logistic growth coalescent (Inc 5).
    #[serde(default)]
    pub growth_rate: f64,
    /// true ⇒ growthCoalescentExpTerm (sampled Ne0/g + hyperpriors + the two moves); false ⇒
    /// growthCoalescentExpTermFixed (density only, no hyperpriors, no moves).
    #[serde(default)]
    pub sample_growth: bool,
    /// `1/Ne0 ~ Exp(growth_ne_hyper_rate)` present-size hyperprior rate.
    #[serde(default)]
    pub growth_ne_hyper_rate: f64,
    /// SD σ_g of the signed growth-rate prior `g ~ Normal(0, σ_g)`.  SHARED with the logistic.
    #[serde(default)]
    pub growth_rate_sd: f64,
    /// Initial RW step σ for the growth-rate slide (default 0.3; FIXED at burnIn=0 — the slide's
    /// adapt guards `if(!isBurnIn) return`, so it never fires for the engine).  SHARED with the logistic.
    #[serde(default)]
    pub growth_slide_sigma: f64,
    /// growth.Ne0Gibbs / growth.growthRateSlide selection weights (0 ⇒ absent).
    #[serde(default)]
    pub w_growth_ne0_gibbs: f64,
    #[serde(default)]
    pub w_growth_rate_slide: f64,
    // --- Logistic-growth coalescent (tree_prior_kind = "growth_logistic"); adds N0, K to the shared g. ---
    /// Resident present size N0 (resampled by growth.N0Slide).
    #[serde(default)]
    pub growth_n0: f64,
    /// Resident carrying capacity K (resampled by growth.KSlide).
    #[serde(default)]
    pub growth_k: f64,
    /// `1/N0 ~ Exp(rate)` / `1/K ~ Exp(rate)` hyperprior rates.
    #[serde(default)]
    pub growth_n0_hyper_rate: f64,
    #[serde(default)]
    pub growth_k_hyper_rate: f64,
    /// growth.N0Slide / growth.KSlide selection weights (0 ⇒ absent).
    #[serde(default)]
    pub w_growth_n0_slide: f64,
    #[serde(default)]
    pub w_growth_k_slide: f64,
    // --- Constant-rate birth-death (tree_prior_kind = "birth_death"); reparam (d, ε). ---
    /// Resident net diversification d = λ−μ (>0; resampled by bd.diversificationSlide).
    #[serde(default)]
    pub bd_diversification: f64,
    /// Resident turnover ε = μ/λ (∈ [0,1); resampled by bd.turnoverSlide).
    #[serde(default)]
    pub bd_turnover: f64,
    /// true ⇒ birthDeathTerm (sampled d/ε + priors + the two slides); false ⇒ birthDeathTermFixed.
    #[serde(default)]
    pub sample_bd: bool,
    /// Exp(rate) prior on d.
    #[serde(default)]
    pub bd_diversification_prior_rate: f64,
    /// Present-day sampling fraction ρ ∈ (0,1] (default 1).
    #[serde(default)]
    pub bd_rho: f64,
    /// Condition on survival of both root children (subtract 2·ln(1−p_0(rootAge))).
    #[serde(default)]
    pub bd_condition_on_survival: bool,
    /// Exp(rate) prior on the root age (sets the height scale).
    #[serde(default)]
    pub bd_root_age_prior_rate: f64,
    /// Initial RW step σ for both bd slides (FIXED at exp(ln σ) — adapt guards isBurnIn).
    #[serde(default)]
    pub bd_slide_sigma: f64,
    /// bd.diversificationSlide / bd.turnoverSlide selection weights (0 ⇒ absent).
    #[serde(default)]
    pub w_bd_diversification_slide: f64,
    #[serde(default)]
    pub w_bd_turnover_slide: f64,
    // --- FBD (tree_prior_kind = "fbd"); reuses bd_diversification/bd_turnover (d,ε) + bd_slide_sigma +
    //     bd_diversification_prior_rate (dRate) + bd_rho (ρ) + bd_root_age_prior_rate + the bd d/ε slides. ---
    /// Resident serial sampling rate ψ (>0; resampled by fbd.serialRateSlide).
    #[serde(default)]
    pub fbd_serial_rate: f64,
    /// true ⇒ fbdTerm (sampled d/ε/ψ + priors + slides); false ⇒ fbdTermFixed (density only).
    #[serde(default)]
    pub sample_fbd: bool,
    /// Exp(rate) prior on ψ.
    #[serde(default)]
    pub fbd_serial_rate_prior_rate: f64,
    /// Condition on sampling ≥1 lineage (subtract ln(1−E(rootAge))) — FBD's conditioning (DISTINCT
    /// from crBD's conditionOnSurvival formula).
    #[serde(default)]
    pub fbd_condition_on_sampling: bool,
    /// fbd.serialRateSlide selection weight (0 ⇒ absent).
    #[serde(default)]
    pub w_fbd_serial_rate_slide: f64,
    /// Inc 18: removal probability r ∈ [0,1] (Gavryushkina 2014 SA).  DEFAULT 1.0 (a bare `#[serde(default)]`
    /// would give 0.0 = all-SA = wrong) ⇒ r=1 ⇒ the density routes through fbd_log_density (byte-identical Inc 7).
    #[serde(default = "fbd_removal_prob_default")]
    pub fbd_removal_prob: f64,
    /// Inc 18: fbd.sampledAncestorToggle selection weight (0 ⇒ absent).
    #[serde(default)]
    pub w_fbd_sa_toggle: f64,
    /// Inc 18: the sampled-ancestor node set (RESOLVED node ids, ascending; empty ⇒ no SAs).
    #[serde(default)]
    pub fbd_sampled_ancestors: Vec<Node>,
    // --- Tip-date uncertainty (`ts/timetree/tip-dates.ts`); an ADDITIVE term composing with ANY tree
    //     prior.  Empty specs ⇒ inert (byte-identical). ---
    /// Uncertain leaves + their age priors (flat wire; scored into mode2_log_prior, moved by tipDateSlide).
    #[serde(default)]
    pub tip_date_specs: Vec<TipDateSpecWire>,
    /// Proposal-window scale for the tip-date slide (mixing-only; default 1).
    #[serde(default)]
    pub tip_date_window_scale: f64,
    /// tipDateSlide selection weight (0 ⇒ absent).
    #[serde(default)]
    pub w_tip_date_slide: f64,
    /// Node-age calibrations (scoring-only additive terms; no move — the node-height moves sample the
    /// MRCA age).  Empty ⇒ inert.  NAIVE (Heled-Drummond correction is Inc 10).
    #[serde(default)]
    pub calibration_specs: Vec<CalibrationSpecWire>,
    /// Inc 17: monophyly constraints (Extension I) — each clade as its RESOLVED leaf node-id set.  The
    /// dated topology move applies `graft_keeps_clades` symmetrically to fwd+rev candidate sets (DB by
    /// support-restriction), and `mode2_log_prior` adds the −∞-or-0 indicator (root-monophyly of each clade).
    /// Empty ⇒ inert (no filter, no indicator) ⇒ byte-identical.
    #[serde(default)]
    pub monophyly_clades: Vec<Vec<Node>>,
    // --- BDSKY (tree_prior_kind = "bdsky"); piecewise-constant per-interval R_e over L intervals. ---
    #[serde(default)]
    pub bdsky_re: Vec<f64>, // per-interval R_e, length L (L = bdsky_re.len())
    #[serde(default)]
    pub bdsky_delta: f64, // shared δ = becoming-uninfectious rate
    #[serde(default)]
    pub bdsky_s: f64, // shared sampling proportion s ∈ (0,1)
    #[serde(default)]
    pub sample_bdsky: bool, // true ⇒ bdskyTerm; false ⇒ bdskyTermFixed
    #[serde(default)]
    pub bdsky_rho: f64, // ρ (DEFAULT 0 — serial epidemic)
    #[serde(default)]
    pub bdsky_condition_on_sampling: bool,
    #[serde(default)]
    pub bdsky_change_times: Vec<f64>, // explicit interior boundaries (len L−1), or empty ⇒ equidistant
    #[serde(default)]
    pub bdsky_re_log_mean: f64, // R_e ~ LogNormal(M, σ) prior
    #[serde(default)]
    pub bdsky_re_log_sd: f64,
    #[serde(default)]
    pub bdsky_delta_prior_rate: f64, // δ ~ Exp(rate)
    #[serde(default)]
    pub bdsky_root_age_prior_rate: f64,
    #[serde(default)]
    pub bdsky_slide_sigma: f64, // shared initialSigma for all 3 slides
    #[serde(default)]
    pub w_bdsky_re_slide: f64,
    #[serde(default)]
    pub w_bdsky_delta_slide: f64,
    #[serde(default)]
    pub w_bdsky_s_slide: f64,
    // --- BDSIR (tree_prior_kind = "bdsir"); per-interval R_e PINNED by the SIR RK4 solve. ---
    #[serde(default)]
    pub bdsir_r0: f64,
    #[serde(default)]
    pub bdsir_delta: f64,
    #[serde(default)]
    pub bdsir_s: f64,
    #[serde(default)]
    pub bdsir_n: f64,
    #[serde(default)]
    pub sample_bdsir: bool,
    #[serde(default)]
    pub sample_bdsir_n: bool,
    #[serde(default)]
    pub bdsir_intervals: usize, // L (wire MUST send it — no serde-0 fallback)
    #[serde(default)]
    pub bdsir_rho: f64, // ρ (default 0 — serial epidemic)
    #[serde(default)]
    pub bdsir_condition_on_sampling: bool,
    #[serde(default = "bdsir_substeps_default")]
    pub bdsir_substeps: i64, // −1 ⇒ None (undefined ⇒ 20·L); else Some(v)
    #[serde(default)]
    pub bdsir_r0_log_mean: f64,
    #[serde(default)]
    pub bdsir_r0_log_sd: f64,
    #[serde(default)]
    pub bdsir_delta_prior_rate: f64,
    #[serde(default)]
    pub bdsir_n_log_mean: f64,
    #[serde(default)]
    pub bdsir_n_log_sd: f64,
    #[serde(default)]
    pub bdsir_root_age_prior_rate: f64,
    #[serde(default)]
    pub bdsir_slide_sigma: f64,
    #[serde(default)]
    pub w_bdsir_r0_slide: f64,
    #[serde(default)]
    pub w_bdsir_delta_slide: f64,
    #[serde(default)]
    pub w_bdsir_s_slide: f64,
    #[serde(default)]
    pub w_bdsir_n_slide: f64,
    // --- PhyDyn (tree_prior_kind = "phydyn"); SIR-coalescent Ne pinned by RK4 + hazard accumulator. ---
    #[serde(default)]
    pub phydyn_r0: f64,
    #[serde(default)]
    pub phydyn_gamma: f64,
    #[serde(default)]
    pub phydyn_origin: f64, // SAMPLED scalar strictly above the root
    #[serde(default)]
    pub phydyn_n: f64,
    #[serde(default)]
    pub sample_phydyn: bool,
    #[serde(default)]
    pub sample_phydyn_n: bool,
    #[serde(default = "phydyn_substeps_default")]
    pub phydyn_substeps: i64, // −1 ⇒ None ⇒ phydyn_substeps_for
    #[serde(default)]
    pub phydyn_r0_log_mean: f64,
    #[serde(default)]
    pub phydyn_r0_log_sd: f64,
    #[serde(default)]
    pub phydyn_gamma_prior_rate: f64,
    #[serde(default)]
    pub phydyn_origin_prior_rate: f64,
    #[serde(default)]
    pub phydyn_n_log_mean: f64,
    #[serde(default)]
    pub phydyn_n_log_sd: f64,
    #[serde(default)]
    pub phydyn_slide_sigma: f64,
    #[serde(default)]
    pub w_phydyn_r0_slide: f64,
    #[serde(default)]
    pub w_phydyn_gamma_slide: f64,
    #[serde(default)]
    pub w_phydyn_origin_slide: f64,
    #[serde(default)]
    pub w_phydyn_n_slide: f64,
    // --- EpiInf (tree_prior_kind = "epiinf"); scalar R_e/δ/s; ρ default 0; origin = root age. ---
    #[serde(default)]
    pub epiinf_re: f64,
    #[serde(default)]
    pub epiinf_delta: f64,
    #[serde(default)]
    pub epiinf_s: f64,
    #[serde(default)]
    pub sample_epiinf: bool,
    #[serde(default)]
    pub epiinf_rho: f64, // ρ (default 0 — ongoing serial epidemic)
    #[serde(default)]
    pub epiinf_condition_on_sampling: bool,
    #[serde(default = "epiinf_substeps_default")]
    pub epiinf_substeps: i64, // −1 ⇒ None ⇒ 100
    #[serde(default)]
    pub epiinf_re_log_mean: f64,
    #[serde(default)]
    pub epiinf_re_log_sd: f64,
    #[serde(default)]
    pub epiinf_delta_prior_rate: f64,
    #[serde(default)]
    pub epiinf_root_age_prior_rate: f64,
    #[serde(default)]
    pub epiinf_slide_sigma: f64,
    #[serde(default)]
    pub w_epiinf_re_slide: f64,
    #[serde(default)]
    pub w_epiinf_delta_slide: f64,
    #[serde(default)]
    pub w_epiinf_s_slide: f64,
    // --- BDMM (tree_prior_kind = "bdmm"); per-type R_e skyline + forward migration + optional origin-freq. ---
    #[serde(default)]
    pub sample_bdmm: bool,
    #[serde(default)]
    pub bdmm_k: usize, // #types (EXPLICIT)
    #[serde(default)]
    pub bdmm_intervals: usize, // L (default 1)
    #[serde(default)]
    pub bdmm_change_times: Vec<f64>, // L−1 interior boundaries; [] ⇒ equidistant
    #[serde(default)]
    pub bdmm_re: Vec<f64>, // L·K interval-major Re[ℓ·K+i]
    #[serde(default)]
    pub bdmm_delta: Vec<f64>, // len 1 (shared) or L
    #[serde(default)]
    pub bdmm_s: Vec<f64>, // len 1 or L
    #[serde(default)]
    pub bdmm_migration: Vec<f64>, // K(K−1) row-major, or L·K(K−1) interval-major
    #[serde(default)]
    pub bdmm_origin_freq: Vec<f64>, // K (opt-in) or [] ⇒ uniform 1/K
    #[serde(default)]
    pub bdmm_rho: Vec<f64>, // K per-type sampling fraction (default 0)
    #[serde(default)]
    pub bdmm_condition_on_sampling: bool,
    #[serde(default)]
    pub bdmm_re_log_mean: f64,
    #[serde(default)]
    pub bdmm_re_log_sd: f64,
    #[serde(default)]
    pub bdmm_delta_prior_rate: f64,
    #[serde(default)]
    pub bdmm_mig_prior_rate: f64,
    #[serde(default)]
    pub bdmm_root_age_prior_rate: f64,
    #[serde(default)]
    pub bdmm_origin_freq_alpha: f64,
    #[serde(default)]
    pub bdmm_skyline_delta: bool,
    #[serde(default)]
    pub bdmm_skyline_s: bool,
    #[serde(default)]
    pub bdmm_skyline_mig: bool,
    #[serde(default)]
    pub bdmm_slide_sigma: f64, // scalar slides (log-round-tripped in-arm)
    #[serde(default)]
    pub bdmm_mig_sigma: f64, // mig PositiveVectorSlide (NOT round-tripped; adapts at iter 99)
    #[serde(default)]
    pub bdmm_origin_freq_conc: f64,
    #[serde(default)]
    pub sample_bdmm_origin_freq: bool,
    #[serde(default)]
    pub bdmm_leaf_types: Vec<(Node, i64)>, // TS-resolved integer type per leaf (TOTAL over leaves)
    #[serde(default)]
    pub w_bdmm_re_slide: f64,
    #[serde(default)]
    pub w_bdmm_delta_slide: f64,
    #[serde(default)]
    pub w_bdmm_s_slide: f64,
    #[serde(default)]
    pub w_bdmm_mig_slide: f64,
    #[serde(default)]
    pub w_bdmm_origin_freq_slide: f64,
    // --- MASCO / MASCOT structured coalescent (tree_prior_kind = "masco"); per-deme Ne (constant or
    // skyline) + BACKWARD migration; per-lineage deme-prob propagated through the shared Padé expm. ---
    #[serde(default)]
    pub mascot_k: usize, // K = #demes (EXPLICIT)
    #[serde(default)]
    pub mascot_ne: Vec<f64>, // K or L·K, interval-major [interval][deme]
    #[serde(default)]
    pub mascot_migration: Vec<f64>, // K(K−1) row-major off-diagonal backward rates
    #[serde(default)]
    pub mascot_intervals: usize, // L (default 1 = constant Ne)
    #[serde(default)]
    pub mascot_change_times: Vec<f64>, // L−1 interior boundaries; [] ⇒ equidistant
    #[serde(default)]
    pub mascot_leaf_demes: Vec<(Node, i64)>, // TS-resolved integer deme per leaf (TOTAL over leaves)
    #[serde(default = "mascot_rate_default")]
    pub mascot_ne_hyper_rate: f64, // 1/Ne_k ~ Exp(rate); default 1
    #[serde(default = "mascot_rate_default")]
    pub mascot_mig_prior_rate: f64, // M_{kl} ~ Exp(rate); default 1
    #[serde(default = "mascot_nsub_default")]
    pub mascot_nsub: usize, // no-coalescence integral sub-steps; default 16 (EXPLICIT — mismatch = ~1e-11 canary)
    #[serde(default = "mascot_sigma_default")]
    pub mascot_ne_sigma: f64, // NeSlide PositiveVectorSlide step (NOT round-tripped; adapts at iter 99)
    #[serde(default = "mascot_sigma_default")]
    pub mascot_mig_sigma: f64, // migSlide PositiveVectorSlide step
    #[serde(default)]
    pub w_mascot_ne_slide: f64,
    #[serde(default)]
    pub w_mascot_mig_slide: f64,
    // --- SEIR-PhyDyn structured-SIR coalescent (tree_prior_kind = "seir"); per-deme SIR-pinned Ne +
    // BACKWARD migration; shares MASCO's deme-prob/expm core + PhyDyn's per-deme SIR trajectory. ---
    #[serde(default)]
    pub seir_k: usize, // K = #demes
    #[serde(default)]
    pub seir_r0: Vec<f64>, // (K,) per-deme R0_i
    #[serde(default)]
    pub seir_gamma: f64, // shared recovery γ
    #[serde(default)]
    pub seir_origin: f64, // shared epidemic origin (>rootAge)
    #[serde(default)]
    pub seir_n: Vec<f64>, // (K,) per-deme population N_i
    #[serde(default)]
    pub seir_migration: Vec<f64>, // K(K−1) off-diagonal BACKWARD migration rates
    #[serde(default)]
    pub seir_leaf_demes: Vec<(Node, i64)>, // TS-resolved integer deme per leaf (node-keyed, like mascot)
    #[serde(default = "seir_i0_default")]
    pub seir_i0: f64, // I(0) seed (default 1)
    #[serde(default = "seir_substeps_default")]
    pub seir_substeps: i64, // per-deme SIR RK4 substeps; −1 ⇒ seir_sir_substeps
    #[serde(default = "mascot_nsub_default")]
    pub seir_nsub: usize, // no-coalescence integral sub-steps (default 16)
    #[serde(default)]
    pub sample_seir: bool, // sampled (R0/γ/origin/mig priors + N>#leaves guard) vs fixed (density + origin prior)
    #[serde(default)]
    pub sample_seir_n: bool, // sample N (opt-in)
    #[serde(default = "seir_r0_logmean_default")]
    pub seir_r0_log_mean: f64,
    #[serde(default = "seir_r0_logsd_default")]
    pub seir_r0_log_sd: f64,
    #[serde(default = "mascot_rate_default")]
    pub seir_gamma_prior_rate: f64,
    #[serde(default = "mascot_rate_default")]
    pub seir_origin_prior_rate: f64,
    #[serde(default = "mascot_rate_default")]
    pub seir_mig_prior_rate: f64,
    #[serde(default)]
    pub seir_n_log_mean: Vec<f64>, // PER-DEME (TS nPriorLogMean ?? ln(N_i)); empty ⇒ parse fills ln(seir_n[i])
    #[serde(default = "mascot_rate_default")]
    pub seir_n_log_sd: f64, // TS default 1 (single scalar — TS uses one nLogSd)
    #[serde(default = "seir_initial_sigma_default")]
    pub seir_initial_sigma: f64, // R0/γ/origin/N slide σ (NOT round-tripped; adapts at iter 99)
    #[serde(default = "mascot_sigma_default")]
    pub seir_mig_sigma: f64, // migSlide σ (default 0.4)
    #[serde(default)]
    pub w_seir_r0_slide: f64,
    #[serde(default)]
    pub w_seir_gamma_slide: f64,
    #[serde(default)]
    pub w_seir_origin_slide: f64,
    #[serde(default)]
    pub w_seir_mig_slide: f64,
    #[serde(default)]
    pub w_seir_n_slide: f64,
    // --- dated-topology moves (timeValidSlide / timeValidSlideMtm; require UCLN). BUILTIN CoreMoves. ---
    #[serde(default)]
    pub w_time_valid_slide: f64,
    #[serde(default)]
    pub w_time_valid_slide_mtm: f64,
    #[serde(default = "timevalid_reach_default")]
    pub slide_reach: f64, // ∞ ⇒ no reach filter
    #[serde(default = "timevalid_tries_default")]
    pub pendant_tries: usize, // K for the mtm variant
}

/// Resident Mode-2 state (the source of truth; `history.branch_length` is derived from it).
#[derive(Clone)]
pub struct Mode2State {
    pub root: Node,
    pub tree_prior_kind: TreePriorKind,
    pub node_times: FxHashMap<Node, f64>,
    pub clock_rates: FxHashMap<BranchKey, f64>,
    pub ne: f64,
    pub sample_ne: bool,
    pub ne_hyper_rate: f64,
    pub clock_log_mean: f64,
    pub clock_log_sd: f64,
    pub w_node_height: f64,
    pub w_times_scaling: f64,
    pub w_root_height: f64,
    pub w_up_down: f64,
    pub w_ne_gibbs: f64,
    pub time_log_scale_bound: f64,
    pub ud_log_scale_bound: f64,
    pub ucln: bool,
    pub clock_rate_log_scale_bound: f64,
    pub w_clock_rate_slide: f64,
    pub w_clock_rate_swap: f64,
    pub yule_lambda: f64,
    pub sample_yule_lambda: bool,
    pub yule_lambda_prior_rate: f64,
    pub yule_root_age_prior_rate: f64,
    pub w_yule_lambda_gibbs: f64,
    pub growth_ne0: f64,
    pub growth_rate: f64,
    pub sample_growth: bool,
    pub growth_ne_hyper_rate: f64,
    pub growth_rate_sd: f64,
    pub growth_slide_sigma: f64,
    pub w_growth_ne0_gibbs: f64,
    pub w_growth_rate_slide: f64,
    pub growth_n0: f64,
    pub growth_k: f64,
    pub growth_n0_hyper_rate: f64,
    pub growth_k_hyper_rate: f64,
    pub w_growth_n0_slide: f64,
    pub w_growth_k_slide: f64,
    pub bd_diversification: f64,
    pub bd_turnover: f64,
    pub sample_bd: bool,
    pub bd_diversification_prior_rate: f64,
    pub bd_rho: f64,
    pub bd_condition_on_survival: bool,
    pub bd_root_age_prior_rate: f64,
    pub bd_slide_sigma: f64,
    pub w_bd_diversification_slide: f64,
    pub w_bd_turnover_slide: f64,
    pub fbd_serial_rate: f64,
    pub sample_fbd: bool,
    pub fbd_serial_rate_prior_rate: f64,
    pub fbd_condition_on_sampling: bool,
    pub w_fbd_serial_rate_slide: f64,
    /// Inc 18: removal probability r ∈ [0,1] (r=1 ⇒ Inc-7 density path).
    pub fbd_removal_prob: f64,
    /// Inc 18: fbd.sampledAncestorToggle selection weight (0 ⇒ absent).
    pub w_fbd_sa_toggle: f64,
    /// Inc 18: the RESIDENT sampled-ancestor node set (mirrors the TS `fbd.sampledAncestors` slot; empty at start).
    pub sampled_ancestors: FxHashSet<Node>,
    pub tip_date_specs: Vec<TipDateSpec>,
    pub tip_date_window_scale: f64,
    pub w_tip_date_slide: f64,
    pub calibration_specs: Vec<CalibrationSpec>,
    /// Inc 17: monophyly clades as resolved leaf node-id sets (empty ⇒ inert).
    pub monophyly_clades: Vec<Vec<Node>>,
    pub bdsky_re: Vec<f64>,
    pub bdsky_delta: f64,
    pub bdsky_s: f64,
    pub sample_bdsky: bool,
    pub bdsky_rho: f64,
    pub bdsky_condition_on_sampling: bool,
    pub bdsky_change_times: Vec<f64>,
    pub bdsky_re_log_mean: f64,
    pub bdsky_re_log_sd: f64,
    pub bdsky_delta_prior_rate: f64,
    pub bdsky_root_age_prior_rate: f64,
    pub bdsky_slide_sigma: f64,
    pub w_bdsky_re_slide: f64,
    pub w_bdsky_delta_slide: f64,
    pub w_bdsky_s_slide: f64,
    pub bdsir_r0: f64,
    pub bdsir_delta: f64,
    pub bdsir_s: f64,
    pub bdsir_n: f64,
    pub sample_bdsir: bool,
    pub sample_bdsir_n: bool,
    pub bdsir_intervals: usize,
    pub bdsir_rho: f64,
    pub bdsir_condition_on_sampling: bool,
    pub bdsir_substeps: i64,
    pub bdsir_r0_log_mean: f64,
    pub bdsir_r0_log_sd: f64,
    pub bdsir_delta_prior_rate: f64,
    pub bdsir_n_log_mean: f64,
    pub bdsir_n_log_sd: f64,
    pub bdsir_root_age_prior_rate: f64,
    pub bdsir_slide_sigma: f64,
    pub w_bdsir_r0_slide: f64,
    pub w_bdsir_delta_slide: f64,
    pub w_bdsir_s_slide: f64,
    pub w_bdsir_n_slide: f64,
    pub phydyn_r0: f64,
    pub phydyn_gamma: f64,
    pub phydyn_origin: f64,
    pub phydyn_n: f64,
    pub sample_phydyn: bool,
    pub sample_phydyn_n: bool,
    pub phydyn_substeps: i64,
    pub phydyn_r0_log_mean: f64,
    pub phydyn_r0_log_sd: f64,
    pub phydyn_gamma_prior_rate: f64,
    pub phydyn_origin_prior_rate: f64,
    pub phydyn_n_log_mean: f64,
    pub phydyn_n_log_sd: f64,
    pub phydyn_slide_sigma: f64,
    pub w_phydyn_r0_slide: f64,
    pub w_phydyn_gamma_slide: f64,
    pub w_phydyn_origin_slide: f64,
    pub w_phydyn_n_slide: f64,
    pub epiinf_re: f64,
    pub epiinf_delta: f64,
    pub epiinf_s: f64,
    pub sample_epiinf: bool,
    pub epiinf_rho: f64,
    pub epiinf_condition_on_sampling: bool,
    pub epiinf_substeps: i64,
    pub epiinf_re_log_mean: f64,
    pub epiinf_re_log_sd: f64,
    pub epiinf_delta_prior_rate: f64,
    pub epiinf_root_age_prior_rate: f64,
    pub epiinf_slide_sigma: f64,
    pub w_epiinf_re_slide: f64,
    pub w_epiinf_delta_slide: f64,
    pub w_epiinf_s_slide: f64,
    pub sample_bdmm: bool,
    pub bdmm_k: usize,
    pub bdmm_intervals: usize,
    pub bdmm_change_times: Vec<f64>,
    pub bdmm_re: Vec<f64>,
    pub bdmm_delta: Vec<f64>,
    pub bdmm_s: Vec<f64>,
    pub bdmm_migration: Vec<f64>,
    pub bdmm_origin_freq: Vec<f64>,
    pub bdmm_rho: Vec<f64>,
    pub bdmm_condition_on_sampling: bool,
    pub bdmm_re_log_mean: f64,
    pub bdmm_re_log_sd: f64,
    pub bdmm_delta_prior_rate: f64,
    pub bdmm_mig_prior_rate: f64,
    pub bdmm_root_age_prior_rate: f64,
    pub bdmm_origin_freq_alpha: f64,
    pub bdmm_skyline_delta: bool,
    pub bdmm_skyline_s: bool,
    pub bdmm_skyline_mig: bool,
    pub bdmm_slide_sigma: f64,
    pub bdmm_mig_sigma: f64,
    pub bdmm_origin_freq_conc: f64,
    pub sample_bdmm_origin_freq: bool,
    pub bdmm_leaf_types: FxHashMap<Node, usize>,
    pub w_bdmm_re_slide: f64,
    pub w_bdmm_delta_slide: f64,
    pub w_bdmm_s_slide: f64,
    pub w_bdmm_mig_slide: f64,
    pub w_bdmm_origin_freq_slide: f64,
    /// mig-slide (op 52) acceptance window (proposed, accepted) — adapts bdmm_mig_sigma at iter 99 (the
    /// PositiveVectorSlide has NO isBurnIn guard, unlike the scalar slides). Runtime state, not wired.
    pub bdmm_mig_win: (u64, u64),
    /// CO-4 Tier B: originFreqSlide (op 53) acceptance window — the OriginFreqDirichletSlide is GUARDED
    /// (`if(!isBurnIn) return`) and adapts the Dirichlet CONCENTRATION `conc` (NOT a log-slide σ): during
    /// burn-in `conc = clamp(conc·exp(0.30 − acc), 1, 1e6)` (target 0.30).  Runtime state, not serialized.
    pub bdmm_origin_freq_win: (u64, u64),
    // --- MASCO / MASCOT structured coalescent ---
    pub mascot_k: usize,
    pub mascot_ne: Vec<f64>,
    pub mascot_migration: Vec<f64>,
    pub mascot_intervals: usize,
    pub mascot_change_times: Vec<f64>,
    pub mascot_leaf_demes: FxHashMap<Node, usize>,
    pub mascot_ne_hyper_rate: f64,
    pub mascot_mig_prior_rate: f64,
    pub mascot_nsub: usize,
    pub mascot_ne_sigma: f64,
    pub mascot_mig_sigma: f64,
    pub w_mascot_ne_slide: f64,
    pub w_mascot_mig_slide: f64,
    /// NeSlide (op 57) / migSlide (op 58) acceptance windows (proposed, accepted) — BOTH adapt their
    /// sigma at iter 99 (no isBurnIn guard, clamp max 10). Runtime state, not wired.
    pub mascot_ne_win: (u64, u64),
    pub mascot_mig_win: (u64, u64),
    // --- SEIR-PhyDyn structured-SIR coalescent ---
    pub seir_k: usize,
    pub seir_r0: Vec<f64>,
    pub seir_gamma: f64,
    pub seir_origin: f64,
    pub seir_n: Vec<f64>,
    pub seir_migration: Vec<f64>,
    pub seir_leaf_demes: FxHashMap<Node, usize>,
    pub seir_i0: f64,
    pub seir_substeps: i64,
    pub seir_nsub: usize,
    pub sample_seir: bool,
    pub sample_seir_n: bool,
    pub seir_r0_log_mean: f64,
    pub seir_r0_log_sd: f64,
    pub seir_gamma_prior_rate: f64,
    pub seir_origin_prior_rate: f64,
    pub seir_mig_prior_rate: f64,
    pub seir_n_log_mean: Vec<f64>, // per-deme N~LogNormal log-mean (TS nPriorLogMean ?? ln(N_i))
    pub seir_n_log_sd: f64,
    /// Per-slide PositiveVectorSlide σ (R0/γ/origin/N start at `initialSigma`, mig at `migSigma`); each
    /// adapts INDEPENDENTLY at iter 99 (no isBurnIn guard, clamp max 10). NOT round-tripped.
    pub seir_r0_sigma: f64,
    pub seir_gamma_sigma: f64,
    pub seir_origin_sigma: f64,
    pub seir_mig_sigma: f64,
    pub seir_n_sigma: f64,
    pub w_seir_r0_slide: f64,
    pub w_seir_gamma_slide: f64,
    pub w_seir_origin_slide: f64,
    pub w_seir_mig_slide: f64,
    pub w_seir_n_slide: f64,
    /// Per-slide acceptance windows (proposed, accepted) since the last adapt (ops 99-103).
    pub seir_r0_win: (u64, u64),
    pub seir_gamma_win: (u64, u64),
    pub seir_origin_win: (u64, u64),
    pub seir_mig_win: (u64, u64),
    pub seir_n_win: (u64, u64),
    pub w_time_valid_slide: f64,
    pub w_time_valid_slide_mtm: f64,
    pub slide_reach: f64,
    pub pendant_tries: usize,
}

/// ⚠ **THE SLOT AND TRACE VOCABULARIES DIVERGE HERE MORE THAN ANYWHERE ELSE, and that is correct.**
/// The scalar trace carries ONE Mode-2 column, `tree.ne`, so `trace_entries` returns one pair; the
/// SLOT declaration below names 38.  ⛔ An earlier version of this note said the partial declaration
/// was *"its own increment"* — that increment is this one, and the note is retired with it rather
/// than left to read as an open item.  What remains open is the STRUCTURE, not the declaration.
///
/// ⬜ Whether `tree.ne` should be traced at all under a NON-coalescent prior is a separate,
/// unanswered question: `self.ne` is then whatever it was initialised to, so the column is a
/// constant. Changing it would move a user-visible trace vocabulary and re-baseline every
/// trace-comparing gate, so it is NAMED here and not taken as a rider on a declaration change.
///
/// The dated time-tree's state — node ages, per-branch clock rates, the root, and whichever tree
/// prior's parameters are active.
///
/// ⛔⛔ **IT DECLARED ONE SLOT AND IS 216 FIELDS WIDE.**  ✔ MEASURED: the reference has **12
/// separate tree-prior terms** (`ts/timetree/tree-prior-registry.ts`), each a descriptor owning its
/// own `stateSchema`; the port has ONE struct covering **13** `TreePriorKind` variants (the twelve
/// selectable priors plus the DEFAULT constant coalescent, which the registry does not list) — and
/// it declared `coalescent.Ne`.  `Mode2ResumeState` meanwhile carries the node ages, the clock
/// rates, the root, the FBD sampled-ancestor set and every simple prior's sampled scalars, so a
/// generic channel on the old declaration would have written a dated checkpoint with every
/// tree-prior parameter MISSING and the resume would have succeeded.
///
/// ★ **THE DECLARATION IS MADE FAITHFUL WITHOUT THE STRUCTURAL SPLIT, deliberately.**  The right
/// shape is one resident per tree prior, matching the reference — CLAUDE.md already records that
/// (*"not a 4-way field split but ONE `Term` per tree prior"*) and it is phase-4 work.  A
/// conditional declaration dispatching on `tree_prior_kind` is faithful about the STATE now; it is
/// still wrong about the STRUCTURE, and that is said here rather than left to be discovered.
///
/// ⛔ **THE THREE `tree.*` SLOTS ARE SYSTEM-OWNED IN THE REFERENCE** — `TREE_STATE_SLOT_SPECS`
/// (`ts/tree-state.ts`) declares them as *"reserved names; system-managed by the runner, not claimed
/// by terms"*, and a MOVE sets them with a bare literal.  The port has no runner-owned slot layer,
/// so `Mode2State` is where they live and therefore what declares them.  ⚠ That is the same
/// judgement as `indel.ordering` on `MixDomResident`: an attribution forced by the port's shape, not
/// by the reference's.
///
/// ⚠ **`tree.nodeTimes`/`tree.clockRates` ARE THE FIRST `RealMap` PRODUCERS**, and their keys are
/// `Node`s and packed `BranchKey`s — i.e. exactly the integer-like case where a lexicographic sort
/// disagrees with the reference's own emission order.  They go through
/// [`SlotValue::real_map`](crate::engine::slots::SlotValue::real_map), which applies the measured JS
/// object-key rule.
impl crate::engine::slots::SampledSlots for Mode2State {
    fn slot_names(&self) -> Vec<String> {
        // ⚠ The THREE system-owned slots first, then the ACTIVE prior's — the reference registers a
        // tree-prior term only when that prior is selected, so the set is kind-dependent.
        let mut v = vec![
            "tree.nodeTimes".to_string(),
            "tree.clockRates".to_string(),
            "tree.root".to_string(),
        ];
        let prior: &[&str] = match self.tree_prior_kind {
            TreePriorKind::Coalescent => &["coalescent.Ne"],
            TreePriorKind::Yule => &["yule.lambda"],
            TreePriorKind::GrowthExp => &["growth.Ne0", "growth.growthRate"],
            TreePriorKind::GrowthLogistic => &["growth.N0", "growth.K", "growth.growthRate"],
            TreePriorKind::BirthDeath => &["bd.diversification", "bd.turnover"],
            TreePriorKind::Fbd => &["bd.diversification", "bd.turnover", "fbd.serialRate"],
            TreePriorKind::Bdsky => &["bdsky.Re", "bdsky.delta", "bdsky.s"],
            TreePriorKind::Bdsir => &["bdsir.R0", "bdsir.delta", "bdsir.s"],
            TreePriorKind::Phydyn => &["phydyn.R0", "phydyn.gamma", "phydyn.origin"],
            TreePriorKind::Epiinf => &["epiinf.Re", "epiinf.delta", "epiinf.s"],
            TreePriorKind::Bdmm => &["bdmm.Re", "bdmm.delta", "bdmm.s"],
            TreePriorKind::Masco => &["mascot.Ne", "mascot.migration"],
            TreePriorKind::Seir => &["seirphydyn.R0", "seirphydyn.gamma", "seirphydyn.origin"],
        };
        v.extend(prior.iter().map(|s| s.to_string()));
        // ⚠ The CONDITIONAL slots, each mirroring the reference's own guard: FBD registers
        // `fbd.sampledAncestors` only at r < 1 (`saOn`), BDMM its migration only when there is an
        // off-diagonal (`nOff > 0`) and its origin frequencies only when they are sampled, SEIR the
        // same pair, and BDSIR/PhyDyn/SEIR their population only under `sampleN`.
        if matches!(self.tree_prior_kind, TreePriorKind::Fbd) && self.fbd_removal_prob < 1.0 {
            v.push("fbd.sampledAncestors".to_string());
        }
        if matches!(self.tree_prior_kind, TreePriorKind::Bdmm) {
            if self.bdmm_k > 1 {
                v.push("bdmm.migration".to_string());
            }
            if self.sample_bdmm_origin_freq {
                v.push("bdmm.originFreq".to_string());
            }
        }
        if matches!(self.tree_prior_kind, TreePriorKind::Seir) {
            if self.seir_k > 1 {
                v.push("seirphydyn.migration".to_string());
            }
            if self.sample_seir_n {
                v.push("seirphydyn.N".to_string());
            }
        }
        if matches!(self.tree_prior_kind, TreePriorKind::Bdsir) && self.sample_bdsir_n {
            v.push("bdsir.N".to_string());
        }
        if matches!(self.tree_prior_kind, TreePriorKind::Phydyn) && self.sample_phydyn_n {
            v.push("phydyn.N".to_string());
        }
        v
    }

    fn sampled_slots(&self) -> crate::engine::slots::SlotList {
        use crate::engine::slots::SlotValue;
        let times: Vec<(String, f64)> =
            self.node_times.iter().map(|(n, t)| (n.to_string(), *t)).collect();
        let rates: Vec<(String, f64)> =
            self.clock_rates.iter().map(|(b, r)| (b.to_string(), *r)).collect();
        let mut out = vec![
            ("tree.nodeTimes".to_string(), SlotValue::real_map(times)),
            ("tree.clockRates".to_string(), SlotValue::real_map(rates)),
            ("tree.root".to_string(), SlotValue::IntegerArray(vec![self.root as i64])),
        ];
        match self.tree_prior_kind {
            TreePriorKind::Coalescent => {
                out.push(("coalescent.Ne".to_string(), SlotValue::scalar(self.ne)));
            }
            TreePriorKind::Yule => {
                out.push(("yule.lambda".to_string(), SlotValue::scalar(self.yule_lambda)));
            }
            TreePriorKind::GrowthExp => {
                out.push(("growth.Ne0".to_string(), SlotValue::scalar(self.growth_ne0)));
                out.push(("growth.growthRate".to_string(), SlotValue::scalar(self.growth_rate)));
            }
            TreePriorKind::GrowthLogistic => {
                out.push(("growth.N0".to_string(), SlotValue::scalar(self.growth_n0)));
                out.push(("growth.K".to_string(), SlotValue::scalar(self.growth_k)));
                out.push(("growth.growthRate".to_string(), SlotValue::scalar(self.growth_rate)));
            }
            TreePriorKind::BirthDeath => {
                out.push(("bd.diversification".to_string(), SlotValue::scalar(self.bd_diversification)));
                out.push(("bd.turnover".to_string(), SlotValue::scalar(self.bd_turnover)));
            }
            TreePriorKind::Fbd => {
                out.push(("bd.diversification".to_string(), SlotValue::scalar(self.bd_diversification)));
                out.push(("bd.turnover".to_string(), SlotValue::scalar(self.bd_turnover)));
                out.push(("fbd.serialRate".to_string(), SlotValue::scalar(self.fbd_serial_rate)));
                if self.fbd_removal_prob < 1.0 {
                    // ⛔ SORTED: a `FxHashSet` iteration order is build-history dependent, and this
                    // one is serialised ([[canonical-enumeration-ledger-reproducibility]]).
                    let mut sa: Vec<i64> = self.sampled_ancestors.iter().map(|n| *n as i64).collect();
                    sa.sort_unstable();
                    out.push(("fbd.sampledAncestors".to_string(), SlotValue::IntegerArray(sa)));
                }
            }
            TreePriorKind::Bdsky => {
                out.push(("bdsky.Re".to_string(), SlotValue::RealArray(self.bdsky_re.clone())));
                out.push(("bdsky.delta".to_string(), SlotValue::scalar(self.bdsky_delta)));
                out.push(("bdsky.s".to_string(), SlotValue::scalar(self.bdsky_s)));
            }
            TreePriorKind::Bdsir => {
                out.push(("bdsir.R0".to_string(), SlotValue::scalar(self.bdsir_r0)));
                out.push(("bdsir.delta".to_string(), SlotValue::scalar(self.bdsir_delta)));
                out.push(("bdsir.s".to_string(), SlotValue::scalar(self.bdsir_s)));
                if self.sample_bdsir_n {
                    out.push(("bdsir.N".to_string(), SlotValue::scalar(self.bdsir_n)));
                }
            }
            TreePriorKind::Phydyn => {
                out.push(("phydyn.R0".to_string(), SlotValue::scalar(self.phydyn_r0)));
                out.push(("phydyn.gamma".to_string(), SlotValue::scalar(self.phydyn_gamma)));
                out.push(("phydyn.origin".to_string(), SlotValue::scalar(self.phydyn_origin)));
                if self.sample_phydyn_n {
                    out.push(("phydyn.N".to_string(), SlotValue::scalar(self.phydyn_n)));
                }
            }
            TreePriorKind::Epiinf => {
                out.push(("epiinf.Re".to_string(), SlotValue::scalar(self.epiinf_re)));
                out.push(("epiinf.delta".to_string(), SlotValue::scalar(self.epiinf_delta)));
                out.push(("epiinf.s".to_string(), SlotValue::scalar(self.epiinf_s)));
            }
            TreePriorKind::Bdmm => {
                out.push(("bdmm.Re".to_string(), SlotValue::RealArray(self.bdmm_re.clone())));
                out.push(("bdmm.delta".to_string(), SlotValue::RealArray(self.bdmm_delta.clone())));
                out.push(("bdmm.s".to_string(), SlotValue::RealArray(self.bdmm_s.clone())));
                if self.bdmm_k > 1 {
                    out.push(("bdmm.migration".to_string(), SlotValue::RealArray(self.bdmm_migration.clone())));
                }
                if self.sample_bdmm_origin_freq {
                    out.push(("bdmm.originFreq".to_string(), SlotValue::RealArray(self.bdmm_origin_freq.clone())));
                }
            }
            TreePriorKind::Masco => {
                out.push(("mascot.Ne".to_string(), SlotValue::RealArray(self.mascot_ne.clone())));
                out.push(("mascot.migration".to_string(), SlotValue::RealArray(self.mascot_migration.clone())));
            }
            TreePriorKind::Seir => {
                out.push(("seirphydyn.R0".to_string(), SlotValue::RealArray(self.seir_r0.clone())));
                out.push(("seirphydyn.gamma".to_string(), SlotValue::scalar(self.seir_gamma)));
                out.push(("seirphydyn.origin".to_string(), SlotValue::scalar(self.seir_origin)));
                if self.seir_k > 1 {
                    out.push(("seirphydyn.migration".to_string(), SlotValue::RealArray(self.seir_migration.clone())));
                }
                if self.sample_seir_n {
                    out.push(("seirphydyn.N".to_string(), SlotValue::RealArray(self.seir_n.clone())));
                }
            }
        }
        out
    }

    fn restore_slots(&mut self, slots: &crate::engine::slots::SlotList) -> Result<(), String> {
        use crate::engine::slots::{ints, reals, scalar, slot, SlotValue};
        // the three system-owned slots
        let SlotValue::RealMap(times) = slot(slots, "tree.nodeTimes")? else {
            return Err("slot 'tree.nodeTimes' is not a RealMap".to_string());
        };
        self.node_times = times
            .iter()
            .map(|(k, v)| k.parse::<Node>().map(|n| (n, *v)).map_err(|_| format!("tree.nodeTimes key '{k}' is not a node id")))
            .collect::<Result<_, _>>()?;
        let SlotValue::RealMap(rates) = slot(slots, "tree.clockRates")? else {
            return Err("slot 'tree.clockRates' is not a RealMap".to_string());
        };
        self.clock_rates = rates
            .iter()
            .map(|(k, v)| k.parse::<BranchKey>().map(|b| (b, *v)).map_err(|_| format!("tree.clockRates key '{k}' is not a branch key")))
            .collect::<Result<_, _>>()?;
        match ints(slots, "tree.root")? {
            [r] => self.root = *r as Node,
            other => return Err(format!("slot 'tree.root' has {} element(s), expected one", other.len())),
        }
        match self.tree_prior_kind {
            TreePriorKind::Coalescent => self.ne = scalar(slots, "coalescent.Ne")?,
            TreePriorKind::Yule => self.yule_lambda = scalar(slots, "yule.lambda")?,
            TreePriorKind::GrowthExp => {
                self.growth_ne0 = scalar(slots, "growth.Ne0")?;
                self.growth_rate = scalar(slots, "growth.growthRate")?;
            }
            TreePriorKind::GrowthLogistic => {
                self.growth_n0 = scalar(slots, "growth.N0")?;
                self.growth_k = scalar(slots, "growth.K")?;
                self.growth_rate = scalar(slots, "growth.growthRate")?;
            }
            TreePriorKind::BirthDeath => {
                self.bd_diversification = scalar(slots, "bd.diversification")?;
                self.bd_turnover = scalar(slots, "bd.turnover")?;
            }
            TreePriorKind::Fbd => {
                self.bd_diversification = scalar(slots, "bd.diversification")?;
                self.bd_turnover = scalar(slots, "bd.turnover")?;
                self.fbd_serial_rate = scalar(slots, "fbd.serialRate")?;
                if self.fbd_removal_prob < 1.0 {
                    self.sampled_ancestors =
                        ints(slots, "fbd.sampledAncestors")?.iter().map(|n| *n as Node).collect();
                }
            }
            TreePriorKind::Bdsky => {
                self.bdsky_re = reals(slots, "bdsky.Re")?.to_vec();
                self.bdsky_delta = scalar(slots, "bdsky.delta")?;
                self.bdsky_s = scalar(slots, "bdsky.s")?;
            }
            TreePriorKind::Bdsir => {
                self.bdsir_r0 = scalar(slots, "bdsir.R0")?;
                self.bdsir_delta = scalar(slots, "bdsir.delta")?;
                self.bdsir_s = scalar(slots, "bdsir.s")?;
                if self.sample_bdsir_n {
                    self.bdsir_n = scalar(slots, "bdsir.N")?;
                }
            }
            TreePriorKind::Phydyn => {
                self.phydyn_r0 = scalar(slots, "phydyn.R0")?;
                self.phydyn_gamma = scalar(slots, "phydyn.gamma")?;
                self.phydyn_origin = scalar(slots, "phydyn.origin")?;
                if self.sample_phydyn_n {
                    self.phydyn_n = scalar(slots, "phydyn.N")?;
                }
            }
            TreePriorKind::Epiinf => {
                self.epiinf_re = scalar(slots, "epiinf.Re")?;
                self.epiinf_delta = scalar(slots, "epiinf.delta")?;
                self.epiinf_s = scalar(slots, "epiinf.s")?;
            }
            TreePriorKind::Bdmm => {
                self.bdmm_re = reals(slots, "bdmm.Re")?.to_vec();
                self.bdmm_delta = reals(slots, "bdmm.delta")?.to_vec();
                self.bdmm_s = reals(slots, "bdmm.s")?.to_vec();
                if self.bdmm_k > 1 {
                    self.bdmm_migration = reals(slots, "bdmm.migration")?.to_vec();
                }
                if self.sample_bdmm_origin_freq {
                    self.bdmm_origin_freq = reals(slots, "bdmm.originFreq")?.to_vec();
                }
            }
            TreePriorKind::Masco => {
                self.mascot_ne = reals(slots, "mascot.Ne")?.to_vec();
                self.mascot_migration = reals(slots, "mascot.migration")?.to_vec();
            }
            TreePriorKind::Seir => {
                self.seir_r0 = reals(slots, "seirphydyn.R0")?.to_vec();
                self.seir_gamma = scalar(slots, "seirphydyn.gamma")?;
                self.seir_origin = scalar(slots, "seirphydyn.origin")?;
                if self.seir_k > 1 {
                    self.seir_migration = reals(slots, "seirphydyn.migration")?.to_vec();
                }
                if self.sample_seir_n {
                    self.seir_n = reals(slots, "seirphydyn.N")?.to_vec();
                }
            }
        }
        Ok(())
    }

    fn trace_entries(&self) -> Vec<(String, f64)> {
        vec![("tree.ne".to_string(), self.ne)]
    }
}

/// §I3b resume capture for a Mode-2 dated time-tree run. Captures ONLY the DRIFTED, all-finite state —
/// node ages, per-edge clock rates, the explicit root, the FBD sampled-ancestor set, and the simple-prior
/// sampled scalars/vectors. The CONFIG fields of `Mode2State` (scale bounds, prior rates, hyper-rates — some
/// of which default to `f64::INFINITY`) are deliberately NOT serialized: serde_json renders `f64::INFINITY`
/// as JSON `null` and then fails to read it back, so round-tripping the whole struct is impossible. On resume
/// the config is rebuilt identically by `EngineState::new` from the same CLI; `apply_to` overwrites only the
/// drifted fields, after which the caller re-derives branch lengths from the restored ages/rates and re-scores.
/// The simple-prior slide σ's stay at their init values (those slides carry an `isBurnIn` guard ⇒ no adaptation
/// at burnIn=0 ⇒ no drift to carry). BDMM / MASCO / SEIR (whose slides DO adapt at iter 99) are refused upstream.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct Mode2ResumeState {
    pub root: Node,
    pub node_times: FxHashMap<Node, f64>,
    pub clock_rates: FxHashMap<BranchKey, f64>,
    pub sampled_ancestors: FxHashSet<Node>,
    pub ne: f64,
    pub yule_lambda: f64,
    pub growth_ne0: f64,
    pub growth_rate: f64,
    pub growth_n0: f64,
    pub growth_k: f64,
    pub bd_diversification: f64,
    pub bd_turnover: f64,
    pub fbd_serial_rate: f64,
    pub bdsky_re: Vec<f64>,
    pub bdsky_delta: f64,
    pub bdsky_s: f64,
    pub bdsir_r0: f64,
    pub bdsir_delta: f64,
    pub bdsir_s: f64,
    pub bdsir_n: f64,
    pub phydyn_r0: f64,
    pub phydyn_gamma: f64,
    pub phydyn_origin: f64,
    pub phydyn_n: f64,
    pub epiinf_re: f64,
    pub epiinf_delta: f64,
    pub epiinf_s: f64,
}
impl Mode2ResumeState {
    pub fn from_resident(m: &Mode2State) -> Self {
        Self {
            root: m.root,
            node_times: m.node_times.clone(),
            clock_rates: m.clock_rates.clone(),
            sampled_ancestors: m.sampled_ancestors.clone(),
            ne: m.ne,
            yule_lambda: m.yule_lambda,
            growth_ne0: m.growth_ne0,
            growth_rate: m.growth_rate,
            growth_n0: m.growth_n0,
            growth_k: m.growth_k,
            bd_diversification: m.bd_diversification,
            bd_turnover: m.bd_turnover,
            fbd_serial_rate: m.fbd_serial_rate,
            bdsky_re: m.bdsky_re.clone(),
            bdsky_delta: m.bdsky_delta,
            bdsky_s: m.bdsky_s,
            bdsir_r0: m.bdsir_r0,
            bdsir_delta: m.bdsir_delta,
            bdsir_s: m.bdsir_s,
            bdsir_n: m.bdsir_n,
            phydyn_r0: m.phydyn_r0,
            phydyn_gamma: m.phydyn_gamma,
            phydyn_origin: m.phydyn_origin,
            phydyn_n: m.phydyn_n,
            epiinf_re: m.epiinf_re,
            epiinf_delta: m.epiinf_delta,
            epiinf_s: m.epiinf_s,
        }
    }
    pub fn apply_to(&self, m: &mut Mode2State) {
        m.root = self.root;
        m.node_times = self.node_times.clone();
        m.clock_rates = self.clock_rates.clone();
        m.sampled_ancestors = self.sampled_ancestors.clone();
        m.ne = self.ne;
        m.yule_lambda = self.yule_lambda;
        m.growth_ne0 = self.growth_ne0;
        m.growth_rate = self.growth_rate;
        m.growth_n0 = self.growth_n0;
        m.growth_k = self.growth_k;
        m.bd_diversification = self.bd_diversification;
        m.bd_turnover = self.bd_turnover;
        m.fbd_serial_rate = self.fbd_serial_rate;
        m.bdsky_re = self.bdsky_re.clone();
        m.bdsky_delta = self.bdsky_delta;
        m.bdsky_s = self.bdsky_s;
        m.bdsir_r0 = self.bdsir_r0;
        m.bdsir_delta = self.bdsir_delta;
        m.bdsir_s = self.bdsir_s;
        m.bdsir_n = self.bdsir_n;
        m.phydyn_r0 = self.phydyn_r0;
        m.phydyn_gamma = self.phydyn_gamma;
        m.phydyn_origin = self.phydyn_origin;
        m.phydyn_n = self.phydyn_n;
        m.epiinf_re = self.epiinf_re;
        m.epiinf_delta = self.epiinf_delta;
        m.epiinf_s = self.epiinf_s;
    }
}

pub fn parse_mode2_json(s: &str) -> Option<Mode2State> {
    if s.is_empty() {
        return None;
    }
    let w: Mode2Wire = serde_json::from_str(s).ok()?;
    let mut node_times = FxHashMap::default();
    for &(n, t) in &w.node_times {
        node_times.insert(n, t);
    }
    let mut clock_rates = FxHashMap::default();
    for &(a, b, rate) in &w.clock_rates {
        clock_rates.insert(make_branch_key(a, b), rate);
    }
    // Reproduce TS runMCMC's setup-time refusal (ts/mcmc-runner.ts ~4146): timeValidSlide/-Mtm require a
    // UCLN clock (only uclnClockTerm carries clockHyper; strictClockTerm does not).  TS THROWS when a
    // dated-topology weight is set without UCLN; the engine must refuse the same config (not silently zero
    // the weight and run a differently-weighted chain).  Unreachable via the CLI (which refuses it) but a
    // faithful-port guard, matching the §27c non-reversible-Q release-gate pattern.
    if !w.ucln && (w.w_time_valid_slide > 0.0 || w.w_time_valid_slide_mtm > 0.0) {
        panic!("timeValidSlide/timeValidSlideMtm require a UCLN clock (uclnClockTerm); got a strict clock — refuse (matches TS runMCMC)");
    }
    Some(Mode2State {
        root: w.root,
        tree_prior_kind: w.tree_prior_kind,
        node_times,
        clock_rates,
        ne: w.ne,
        sample_ne: w.sample_ne,
        ne_hyper_rate: w.ne_hyper_rate,
        clock_log_mean: w.clock_log_mean,
        clock_log_sd: w.clock_log_sd,
        w_node_height: w.w_node_height,
        w_times_scaling: w.w_times_scaling,
        w_root_height: w.w_root_height,
        w_up_down: w.w_up_down,
        w_ne_gibbs: w.w_ne_gibbs,
        time_log_scale_bound: w.time_log_scale_bound,
        ud_log_scale_bound: w.ud_log_scale_bound,
        ucln: w.ucln,
        clock_rate_log_scale_bound: w.clock_rate_log_scale_bound,
        w_clock_rate_slide: w.w_clock_rate_slide,
        w_clock_rate_swap: w.w_clock_rate_swap,
        yule_lambda: w.yule_lambda,
        sample_yule_lambda: w.sample_yule_lambda,
        yule_lambda_prior_rate: w.yule_lambda_prior_rate,
        yule_root_age_prior_rate: w.yule_root_age_prior_rate,
        w_yule_lambda_gibbs: w.w_yule_lambda_gibbs,
        growth_ne0: w.growth_ne0,
        growth_rate: w.growth_rate,
        sample_growth: w.sample_growth,
        growth_ne_hyper_rate: w.growth_ne_hyper_rate,
        growth_rate_sd: w.growth_rate_sd,
        growth_slide_sigma: w.growth_slide_sigma,
        w_growth_ne0_gibbs: w.w_growth_ne0_gibbs,
        w_growth_rate_slide: w.w_growth_rate_slide,
        growth_n0: w.growth_n0,
        growth_k: w.growth_k,
        growth_n0_hyper_rate: w.growth_n0_hyper_rate,
        growth_k_hyper_rate: w.growth_k_hyper_rate,
        w_growth_n0_slide: w.w_growth_n0_slide,
        w_growth_k_slide: w.w_growth_k_slide,
        bd_diversification: w.bd_diversification,
        bd_turnover: w.bd_turnover,
        sample_bd: w.sample_bd,
        bd_diversification_prior_rate: w.bd_diversification_prior_rate,
        bd_rho: w.bd_rho,
        bd_condition_on_survival: w.bd_condition_on_survival,
        bd_root_age_prior_rate: w.bd_root_age_prior_rate,
        bd_slide_sigma: w.bd_slide_sigma,
        w_bd_diversification_slide: w.w_bd_diversification_slide,
        w_bd_turnover_slide: w.w_bd_turnover_slide,
        fbd_serial_rate: w.fbd_serial_rate,
        sample_fbd: w.sample_fbd,
        fbd_serial_rate_prior_rate: w.fbd_serial_rate_prior_rate,
        fbd_condition_on_sampling: w.fbd_condition_on_sampling,
        w_fbd_serial_rate_slide: w.w_fbd_serial_rate_slide,
        fbd_removal_prob: w.fbd_removal_prob,
        w_fbd_sa_toggle: w.w_fbd_sa_toggle,
        sampled_ancestors: w.fbd_sampled_ancestors.iter().copied().collect(),
        tip_date_specs: w
            .tip_date_specs
            .iter()
            .map(|s| TipDateSpec {
                node: s.node,
                family: if s.kind == "uniform" {
                    LeafAgeFamily::Uniform { lo: s.lo, hi: s.hi }
                } else {
                    LeafAgeFamily::Normal { mean: s.mean, sd: s.sd }
                },
            })
            .collect(),
        tip_date_window_scale: w.tip_date_window_scale,
        w_tip_date_slide: w.w_tip_date_slide,
        calibration_specs: w
            .calibration_specs
            .iter()
            .map(|c| CalibrationSpec {
                taxa: c.taxa.clone(),
                offset: c.offset,
                family: match c.kind.as_str() {
                    "lognormal" => CalibrationFamily::Lognormal { log_mean: c.log_mean, log_sd: c.log_sd },
                    "exponential" => CalibrationFamily::Exponential { mean: c.mean },
                    "gamma" => CalibrationFamily::Gamma { shape: c.shape, rate: c.rate },
                    "uniform" => CalibrationFamily::Uniform { width: c.width },
                    _ => CalibrationFamily::Normal { mean: c.mean, sd: c.sd },
                },
                hd_correction: c.hd_correction,
                is_root: c.is_root,
            })
            .collect(),
        monophyly_clades: w.monophyly_clades,
        bdsky_re: w.bdsky_re,
        bdsky_delta: w.bdsky_delta,
        bdsky_s: w.bdsky_s,
        sample_bdsky: w.sample_bdsky,
        bdsky_rho: w.bdsky_rho,
        bdsky_condition_on_sampling: w.bdsky_condition_on_sampling,
        bdsky_change_times: w.bdsky_change_times,
        bdsky_re_log_mean: w.bdsky_re_log_mean,
        bdsky_re_log_sd: w.bdsky_re_log_sd,
        bdsky_delta_prior_rate: w.bdsky_delta_prior_rate,
        bdsky_root_age_prior_rate: w.bdsky_root_age_prior_rate,
        bdsky_slide_sigma: w.bdsky_slide_sigma,
        w_bdsky_re_slide: w.w_bdsky_re_slide,
        w_bdsky_delta_slide: w.w_bdsky_delta_slide,
        w_bdsky_s_slide: w.w_bdsky_s_slide,
        bdsir_r0: w.bdsir_r0,
        bdsir_delta: w.bdsir_delta,
        bdsir_s: w.bdsir_s,
        bdsir_n: w.bdsir_n,
        sample_bdsir: w.sample_bdsir,
        sample_bdsir_n: w.sample_bdsir_n,
        bdsir_intervals: w.bdsir_intervals,
        bdsir_rho: w.bdsir_rho,
        bdsir_condition_on_sampling: w.bdsir_condition_on_sampling,
        bdsir_substeps: w.bdsir_substeps,
        bdsir_r0_log_mean: w.bdsir_r0_log_mean,
        bdsir_r0_log_sd: w.bdsir_r0_log_sd,
        bdsir_delta_prior_rate: w.bdsir_delta_prior_rate,
        bdsir_n_log_mean: w.bdsir_n_log_mean,
        bdsir_n_log_sd: w.bdsir_n_log_sd,
        bdsir_root_age_prior_rate: w.bdsir_root_age_prior_rate,
        bdsir_slide_sigma: w.bdsir_slide_sigma,
        w_bdsir_r0_slide: w.w_bdsir_r0_slide,
        w_bdsir_delta_slide: w.w_bdsir_delta_slide,
        w_bdsir_s_slide: w.w_bdsir_s_slide,
        w_bdsir_n_slide: w.w_bdsir_n_slide,
        phydyn_r0: w.phydyn_r0,
        phydyn_gamma: w.phydyn_gamma,
        phydyn_origin: w.phydyn_origin,
        phydyn_n: w.phydyn_n,
        sample_phydyn: w.sample_phydyn,
        sample_phydyn_n: w.sample_phydyn_n,
        phydyn_substeps: w.phydyn_substeps,
        phydyn_r0_log_mean: w.phydyn_r0_log_mean,
        phydyn_r0_log_sd: w.phydyn_r0_log_sd,
        phydyn_gamma_prior_rate: w.phydyn_gamma_prior_rate,
        phydyn_origin_prior_rate: w.phydyn_origin_prior_rate,
        phydyn_n_log_mean: w.phydyn_n_log_mean,
        phydyn_n_log_sd: w.phydyn_n_log_sd,
        phydyn_slide_sigma: w.phydyn_slide_sigma,
        w_phydyn_r0_slide: w.w_phydyn_r0_slide,
        w_phydyn_gamma_slide: w.w_phydyn_gamma_slide,
        w_phydyn_origin_slide: w.w_phydyn_origin_slide,
        w_phydyn_n_slide: w.w_phydyn_n_slide,
        epiinf_re: w.epiinf_re,
        epiinf_delta: w.epiinf_delta,
        epiinf_s: w.epiinf_s,
        sample_epiinf: w.sample_epiinf,
        epiinf_rho: w.epiinf_rho,
        epiinf_condition_on_sampling: w.epiinf_condition_on_sampling,
        epiinf_substeps: w.epiinf_substeps,
        epiinf_re_log_mean: w.epiinf_re_log_mean,
        epiinf_re_log_sd: w.epiinf_re_log_sd,
        epiinf_delta_prior_rate: w.epiinf_delta_prior_rate,
        epiinf_root_age_prior_rate: w.epiinf_root_age_prior_rate,
        epiinf_slide_sigma: w.epiinf_slide_sigma,
        w_epiinf_re_slide: w.w_epiinf_re_slide,
        w_epiinf_delta_slide: w.w_epiinf_delta_slide,
        w_epiinf_s_slide: w.w_epiinf_s_slide,
        sample_bdmm: w.sample_bdmm,
        bdmm_k: w.bdmm_k,
        bdmm_intervals: w.bdmm_intervals,
        bdmm_change_times: w.bdmm_change_times.clone(),
        bdmm_re: w.bdmm_re.clone(),
        bdmm_delta: w.bdmm_delta.clone(),
        bdmm_s: w.bdmm_s.clone(),
        bdmm_migration: w.bdmm_migration.clone(),
        bdmm_origin_freq: w.bdmm_origin_freq.clone(),
        bdmm_rho: w.bdmm_rho.clone(),
        bdmm_condition_on_sampling: w.bdmm_condition_on_sampling,
        bdmm_re_log_mean: w.bdmm_re_log_mean,
        bdmm_re_log_sd: w.bdmm_re_log_sd,
        bdmm_delta_prior_rate: w.bdmm_delta_prior_rate,
        bdmm_mig_prior_rate: w.bdmm_mig_prior_rate,
        bdmm_root_age_prior_rate: w.bdmm_root_age_prior_rate,
        bdmm_origin_freq_alpha: w.bdmm_origin_freq_alpha,
        bdmm_skyline_delta: w.bdmm_skyline_delta,
        bdmm_skyline_s: w.bdmm_skyline_s,
        bdmm_skyline_mig: w.bdmm_skyline_mig,
        bdmm_slide_sigma: w.bdmm_slide_sigma,
        bdmm_mig_sigma: w.bdmm_mig_sigma,
        bdmm_origin_freq_conc: w.bdmm_origin_freq_conc,
        sample_bdmm_origin_freq: w.sample_bdmm_origin_freq,
        bdmm_leaf_types: w.bdmm_leaf_types.iter().map(|&(n, ty)| (n, ty as usize)).collect(),
        w_bdmm_re_slide: w.w_bdmm_re_slide,
        w_bdmm_delta_slide: w.w_bdmm_delta_slide,
        w_bdmm_s_slide: w.w_bdmm_s_slide,
        w_bdmm_mig_slide: w.w_bdmm_mig_slide,
        w_bdmm_origin_freq_slide: w.w_bdmm_origin_freq_slide,
        bdmm_mig_win: (0, 0),
        bdmm_origin_freq_win: (0, 0),
        mascot_k: w.mascot_k,
        mascot_ne: w.mascot_ne,
        mascot_migration: w.mascot_migration,
        mascot_intervals: w.mascot_intervals,
        mascot_change_times: w.mascot_change_times,
        mascot_leaf_demes: w.mascot_leaf_demes.iter().map(|&(n, d)| (n, d as usize)).collect(),
        mascot_ne_hyper_rate: w.mascot_ne_hyper_rate,
        mascot_mig_prior_rate: w.mascot_mig_prior_rate,
        mascot_nsub: w.mascot_nsub,
        mascot_ne_sigma: w.mascot_ne_sigma,
        mascot_mig_sigma: w.mascot_mig_sigma,
        w_mascot_ne_slide: w.w_mascot_ne_slide,
        w_mascot_mig_slide: w.w_mascot_mig_slide,
        mascot_ne_win: (0, 0),
        mascot_mig_win: (0, 0),
        seir_k: w.seir_k,
        seir_r0: w.seir_r0,
        seir_gamma: w.seir_gamma,
        seir_origin: w.seir_origin,
        seir_n: w.seir_n.clone(),
        seir_migration: w.seir_migration,
        seir_leaf_demes: w.seir_leaf_demes.iter().map(|&(n, d)| (n, d as usize)).collect(),
        seir_i0: w.seir_i0,
        seir_substeps: w.seir_substeps,
        seir_nsub: w.seir_nsub,
        sample_seir: w.sample_seir,
        sample_seir_n: w.sample_seir_n,
        seir_r0_log_mean: w.seir_r0_log_mean,
        seir_r0_log_sd: w.seir_r0_log_sd,
        seir_gamma_prior_rate: w.seir_gamma_prior_rate,
        seir_origin_prior_rate: w.seir_origin_prior_rate,
        seir_mig_prior_rate: w.seir_mig_prior_rate,
        // Per-deme N-prior log-mean: empty wire ⇒ TS default nPriorLogMean ?? ln(fixedN[i]) = ln(seir_n[i]).
        seir_n_log_mean: if w.seir_n_log_mean.is_empty() {
            w.seir_n.iter().map(|&n| n.dln()).collect()
        } else {
            w.seir_n_log_mean
        },
        seir_n_log_sd: w.seir_n_log_sd,
        // The 4 non-mig slides start at initialSigma; mig at migSigma. Each adapts independently.
        seir_r0_sigma: w.seir_initial_sigma,
        seir_gamma_sigma: w.seir_initial_sigma,
        seir_origin_sigma: w.seir_initial_sigma,
        seir_mig_sigma: w.seir_mig_sigma,
        seir_n_sigma: w.seir_initial_sigma,
        w_seir_r0_slide: w.w_seir_r0_slide,
        w_seir_gamma_slide: w.w_seir_gamma_slide,
        w_seir_origin_slide: w.w_seir_origin_slide,
        w_seir_mig_slide: w.w_seir_mig_slide,
        w_seir_n_slide: w.w_seir_n_slide,
        seir_r0_win: (0, 0),
        seir_gamma_win: (0, 0),
        seir_origin_win: (0, 0),
        seir_mig_win: (0, 0),
        seir_n_win: (0, 0),
        w_time_valid_slide: w.w_time_valid_slide,
        w_time_valid_slide_mtm: w.w_time_valid_slide_mtm,
        slide_reach: w.slide_reach,
        pendant_tries: w.pendant_tries,
    })
}

/// Port of the TS Mode-2 warm-start derivation (`ts/run-analysis.ts:1224-1306`, the `if(opts.timeTree)` block):
/// build the Mode2Wire JSON from a warm-start tree + branch lengths + optional per-leaf decimal-year dates.
/// The FOUNDATION: constant-coalescent (FIXED Ne = the warm-start MLE) + strict|UCLN clock.  Deterministic (no
/// rng).  Steps (A–G): (A) root = lowest-id degree-2 node, else lowest-id degree≥3; (B) tip ages from dates
/// (dateOrigin = max date, age = origin−date; 0 if contemporaneous); (C) node ages by depth-from-leaves
/// t_n = max_c(t_c + B(n,c)) in canonical (ascending) child order; (D) per-branch ρ = B/dur (floor 1e-6),
/// `logr` accumulated in ASCENDING BranchKey order (the ledger-reproducibility convention — matches the
/// canonicalized TS `for(bk of [...tree].sort())`, the #12/#109 class); (E) M = mean(logr) / σ = max(0.25,
/// √popVar) unless overridden; (F) strict ⇒ all rates = exp(M); (G) Ne = max(1e-3, S/max(1,N−1)) from the
/// coalescent intervals, unless overridden.  Emits the Coalescent-kind wire (per-prior fields omitted ⇒ serde
/// defaults) with the CLI-default move weights (constantCoalescentFixedNe ⇒ sample_ne=false, w_ne_gibbs=0;
/// timeTreeMoves ⇒ w_node_height=w_times_scaling=w_root_height=1; timeTreeRateMoves ⇒ w_up_down=1, and for UCLN
/// w_clock_rate_slide=w_clock_rate_swap=1).  `""`-equivalent (empty return) never happens — errors are Err.
#[allow(clippy::too_many_arguments)]
pub fn derive_mode2_wire(
    tree: &Tree,
    branch_length: &FxHashMap<BranchKey, f64>,
    leaf_dates: &[(Node, f64)],
    strict: bool,
    clock_mean: Option<f64>,
    clock_sd: Option<f64>,
    coalescent_ne: Option<f64>,
    scale_bound: f64,
    tree_prior_overlay: serde_json::Value,
) -> Result<String, String> {
    use crate::numerics::detm::DetMath;
    // (A) root: lowest-id degree-2 node if any, else lowest-id degree≥3 (canonical; matches the TS `.find`
    // for a unique degree-2 root + the sorted degree≥3 fallback).
    let nodes = get_tree_nodes(tree);
    let mut deg2: Vec<Node> = nodes.iter().copied().filter(|&n| degree(n, tree) == 2).collect();
    deg2.sort_unstable();
    let root: Node = if let Some(&r) = deg2.first() {
        r
    } else {
        let mut deg3: Vec<Node> = nodes.iter().copied().filter(|&n| degree(n, tree) >= 3).collect();
        deg3.sort_unstable();
        *deg3.first().ok_or_else(|| "--time-tree needs an internal node (tree too small)".to_string())?
    };
    let dir = directed_topology(tree, root);
    // (B) tip ages from dates.
    let dates: FxHashMap<Node, f64> = leaf_dates.iter().copied().collect();
    let tip_dated = !dates.is_empty();
    let date_origin = if tip_dated {
        dates.values().copied().fold(f64::NEG_INFINITY, f64::max)
    } else {
        0.0
    };
    // (C) node ages by depth-from-leaves (postorder ⇒ children computed first; max over canonical children).
    let mut node_times: FxHashMap<Node, f64> = FxHashMap::default();
    for &n in postorder(tree, root).iter() {
        let kids: &[Node] = dir.children.get(&n).map(|v| v.as_slice()).unwrap_or(&[]);
        if kids.is_empty() {
            let age = if tip_dated {
                date_origin - *dates.get(&n).ok_or_else(|| format!("--dates: leaf {n} has no sampling date"))?
            } else {
                0.0
            };
            node_times.insert(n, age);
        } else {
            let mut t = 0.0f64;
            for &c in kids {
                let b = *branch_length
                    .get(&make_branch_key(n, c))
                    .ok_or_else(|| format!("derive_mode2_wire: missing branch length ({n},{c})"))?;
                t = t.max(node_times[&c] + b);
            }
            node_times.insert(n, t);
        }
    }
    // (D) per-branch clock rates ρ = B/dur, `logr` in ASCENDING BranchKey order.
    let mut keys: Vec<BranchKey> = tree.iter().copied().collect();
    keys.sort_unstable();
    let mut clock_rates: FxHashMap<BranchKey, f64> = FxHashMap::default();
    let mut logr: Vec<f64> = Vec::with_capacity(keys.len());
    for &bk in &keys {
        let (a, b) = parse_branch(bk);
        let (p, c) = if node_times[&a] > node_times[&b] { (a, b) } else { (b, a) };
        let dur = node_times[&p] - node_times[&c];
        let rho = if dur > 0.0 { branch_length[&bk] / dur } else { 1.0 };
        let rho = if rho > 0.0 { rho } else { 1e-6 };
        clock_rates.insert(bk, rho);
        logr.push(rho.dln());
    }
    // (E) clock-prior fit M / σ (or the --clock-mean / --clock-sd overrides).
    let n_r = logr.len() as f64;
    let m = clock_mean.unwrap_or_else(|| logr.iter().sum::<f64>() / n_r);
    let sigma = clock_sd.unwrap_or_else(|| {
        let var = logr.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / n_r;
        0.25f64.max(var.sqrt())
    });
    // (F) strict ⇒ collapse all per-branch rates to the shared exp(M).
    if strict {
        let shared = m.dexp();
        for v in clock_rates.values_mut() {
            *v = shared;
        }
    }
    // (G) coalescent Ne — fixed MLE S/(N−1), floored 1e-3 (or the --coalescent-ne override).
    let (n_coal, s_coal) = coalescent_intervals(tree, &node_times);
    let ne = coalescent_ne.unwrap_or_else(|| 1e-3f64.max(s_coal / 1.0f64.max(n_coal as f64 - 1.0)));
    // Emit the Mode2Wire JSON (Coalescent kind; CLI-default weights).
    let ucln = !strict;
    let mut nt: Vec<(Node, f64)> = node_times.iter().map(|(&n, &t)| (n, t)).collect();
    nt.sort_by_key(|x| x.0);
    let cr: Vec<(Node, Node, f64)> = keys
        .iter()
        .map(|&bk| {
            let (lo, hi) = parse_branch(bk);
            (lo, hi, clock_rates[&bk])
        })
        .collect();
    let wire = serde_json::json!({
        "root": root,
        "node_times": nt,
        "clock_rates": cr,
        "ne": ne, "sample_ne": false, "ne_hyper_rate": 1.0,
        "clock_log_mean": m, "clock_log_sd": sigma,
        "w_node_height": 1.0, "w_times_scaling": 1.0, "w_root_height": 1.0, "w_up_down": 1.0, "w_ne_gibbs": 0.0,
        "time_log_scale_bound": scale_bound, "ud_log_scale_bound": scale_bound,
        "ucln": ucln,
        "clock_rate_log_scale_bound": scale_bound,
        "w_clock_rate_slide": if ucln { 1.0 } else { 0.0 },
        "w_clock_rate_swap": if ucln { 1.0 } else { 0.0 },
    });
    // Overlay the selected non-coalescent tree prior's fields (tree_prior_kind + its params, e.g. the
    // Yule λ-prior block) over the common wire; a non-object overlay (Null for the default coalescent) is
    // inert.  The overlay's `tree_prior_kind` switches the engine's tree_prior_log_density arm; any
    // SAMPLED tree-prior param (yule_lambda) is a placeholder here — run_mcmc_native draws it in
    // registration order (after +Γ/+I), matching the TS term's `sampleInitial`.
    let mut wmap = match wire {
        serde_json::Value::Object(m) => m,
        _ => unreachable!("mode2 wire is an object"),
    };
    if let serde_json::Value::Object(ov) = tree_prior_overlay {
        for (k, v) in ov {
            wmap.insert(k, v);
        }
    }
    Ok(serde_json::Value::Object(wmap).to_string())
}

/// All Mode-2 tree-prior CLI params (the `--yule-*`/`--bd-*`/… flag values), flat so the wasm
/// `engine_derive_mode2_wire` gate can pass them as ONE JSON string (a fixed wasm signature as the
/// tree-prior family grows).  `#[serde(default)]` everywhere ⇒ a prior reads only the fields its arm needs;
/// an absent field defaults to 0/false (the gate / main.rs supply the active prior's fields).  Each new
/// tree prior adds its fields here + an arm in [`tree_prior_overlay`].
#[derive(Clone, Debug, Default, serde::Deserialize)]
pub struct TreePriorCliParams {
    // Yule.
    #[serde(default)] pub yule_lambda_prior: f64,
    #[serde(default)] pub yule_root_prior: f64,
    #[serde(default)] pub yule_weight: f64,
    // Constant-rate birth-death (crBD).
    #[serde(default)] pub bd_diversification_prior: f64,
    #[serde(default)] pub bd_rho: f64,
    #[serde(default)] pub bd_root_prior: f64,
    #[serde(default)] pub bd_condition_on_survival: bool,
    #[serde(default)] pub bd_slide_sigma: f64,
    #[serde(default)] pub bd_initial_diversification: f64,
    #[serde(default)] pub bd_initial_turnover: f64,
    #[serde(default)] pub bd_diversification_weight: f64,
    #[serde(default)] pub bd_turnover_weight: f64,
    // Exponential-growth coalescent.
    #[serde(default)] pub growth_ne_hyper_rate: f64,
    #[serde(default)] pub growth_rate_sd: f64,
    #[serde(default)] pub growth_slide_sigma: f64,
    #[serde(default)] pub growth_initial_ne0: f64,
    #[serde(default)] pub growth_initial_rate: f64,
    #[serde(default)] pub growth_ne0_weight: f64,
    #[serde(default)] pub growth_rate_weight: f64,
    // Logistic-growth coalescent (adds N0, K to the shared signed g; growth_rate_sd/slide_sigma shared).
    #[serde(default)] pub growth_n0_hyper_rate: f64,
    #[serde(default)] pub growth_k_hyper_rate: f64,
    #[serde(default)] pub growth_initial_n0: f64,
    #[serde(default)] pub growth_initial_k: f64,
    #[serde(default)] pub growth_n0_weight: f64,
    #[serde(default)] pub growth_k_weight: f64,
    // FBD (fossilised birth-death, serial): reuses crBD d/ε (own prior rates/weights) + adds the serial rate ψ.
    #[serde(default)] pub fbd_diversification_prior: f64,
    #[serde(default)] pub fbd_serial_rate_prior: f64,
    #[serde(default)] pub fbd_rho: f64,
    #[serde(default)] pub fbd_root_prior: f64,
    #[serde(default)] pub fbd_removal_prob: f64,
    #[serde(default)] pub fbd_initial_serial_rate: f64,
    #[serde(default)] pub fbd_diversification_weight: f64,
    #[serde(default)] pub fbd_turnover_weight: f64,
    #[serde(default)] pub fbd_serial_rate_weight: f64,
    #[serde(default)] pub fbd_sa_weight: f64,
    // BDSKY (birth-death skyline): per-interval R_e over L intervals + shared δ, s.
    #[serde(default)] pub bdsky_intervals: usize,
    #[serde(default)] pub bdsky_change_times: Vec<f64>,
    #[serde(default)] pub bdsky_rho: f64,
    #[serde(default)] pub bdsky_re_log_mean: f64,
    #[serde(default)] pub bdsky_re_log_sd: f64,
    #[serde(default)] pub bdsky_delta_prior: f64,
    #[serde(default)] pub bdsky_root_prior: f64,
    #[serde(default)] pub bdsky_slide_sigma: f64,
    #[serde(default)] pub bdsky_initial_re: f64,
    #[serde(default)] pub bdsky_initial_delta: f64,
    #[serde(default)] pub bdsky_initial_s: f64,
    #[serde(default)] pub bdsky_condition_on_sampling: bool,
    #[serde(default)] pub bdsky_re_weight: f64,
    #[serde(default)] pub bdsky_delta_weight: f64,
    #[serde(default)] pub bdsky_s_weight: f64,
    // BDSIR (birth-death SIR): per-interval R_e pinned by an RK4 SIR solve; free scalars R_0, δ, s [, N].
    #[serde(default)] pub bdsir_intervals: usize,
    #[serde(default)] pub bdsir_rho: f64,
    #[serde(default)] pub bdsir_population: f64,
    #[serde(default)] pub bdsir_sample_n: bool,
    #[serde(default)] pub bdsir_r0_log_mean: f64,
    #[serde(default)] pub bdsir_r0_log_sd: f64,
    #[serde(default)] pub bdsir_delta_prior: f64,
    #[serde(default)] pub bdsir_n_log_mean: f64,
    #[serde(default)] pub bdsir_n_log_sd: f64,
    #[serde(default)] pub bdsir_root_prior: f64,
    #[serde(default)] pub bdsir_slide_sigma: f64,
    #[serde(default)] pub bdsir_initial_r0: f64,
    #[serde(default)] pub bdsir_initial_delta: f64,
    #[serde(default)] pub bdsir_initial_s: f64,
    #[serde(default)] pub bdsir_r0_weight: f64,
    #[serde(default)] pub bdsir_delta_weight: f64,
    #[serde(default)] pub bdsir_s_weight: f64,
    #[serde(default)] pub bdsir_n_weight: f64,
    // PhyDyn (SIR coalescent, Volz): deterministic SIR pins Ne(t); free scalars R_0, γ (pure recovery), origin [, N].
    #[serde(default)] pub phydyn_population: f64,
    #[serde(default)] pub phydyn_sample_n: bool,
    #[serde(default)] pub phydyn_substeps: i64,
    #[serde(default)] pub phydyn_r0_log_mean: f64,
    #[serde(default)] pub phydyn_r0_log_sd: f64,
    #[serde(default)] pub phydyn_gamma_prior: f64,
    #[serde(default)] pub phydyn_origin_prior: f64,
    #[serde(default)] pub phydyn_n_log_mean: f64,
    #[serde(default)] pub phydyn_n_log_sd: f64,
    #[serde(default)] pub phydyn_slide_sigma: f64,
    #[serde(default)] pub phydyn_r0_weight: f64,
    #[serde(default)] pub phydyn_gamma_weight: f64,
    #[serde(default)] pub phydyn_origin_weight: f64,
    #[serde(default)] pub phydyn_n_weight: f64,
    // EpiInf (exact stochastic-epidemic tree density, v1 linear-BD limit): scalar R_e, δ, s.
    #[serde(default)] pub epiinf_rho: f64,
    #[serde(default)] pub epiinf_substeps: i64,
    #[serde(default)] pub epiinf_re_log_mean: f64,
    #[serde(default)] pub epiinf_re_log_sd: f64,
    #[serde(default)] pub epiinf_delta_prior: f64,
    #[serde(default)] pub epiinf_root_prior: f64,
    #[serde(default)] pub epiinf_slide_sigma: f64,
    #[serde(default)] pub epiinf_initial_re: f64,
    #[serde(default)] pub epiinf_initial_delta: f64,
    #[serde(default)] pub epiinf_initial_s: f64,
    #[serde(default)] pub epiinf_re_weight: f64,
    #[serde(default)] pub epiinf_delta_weight: f64,
    #[serde(default)] pub epiinf_s_weight: f64,
    // --- BDMM (structured; the per-leaf type vector rides IN the overlay — the overlay-merge delivers it to
    // the wire's bdmm_leaf_types field, so no new wasm arg is needed). ---
    #[serde(default)] pub bdmm_k: usize,
    #[serde(default)] pub bdmm_intervals: usize,
    #[serde(default)] pub bdmm_change_times: Vec<f64>,
    #[serde(default)] pub bdmm_rho: Vec<f64>,
    #[serde(default)] pub bdmm_re_log_mean: f64,
    #[serde(default)] pub bdmm_re_log_sd: f64,
    #[serde(default)] pub bdmm_delta_prior: f64,
    #[serde(default)] pub bdmm_mig_prior: f64,
    #[serde(default)] pub bdmm_root_prior: f64,
    #[serde(default)] pub bdmm_origin_freq_alpha: f64,
    #[serde(default)] pub bdmm_skyline_delta: bool,
    #[serde(default)] pub bdmm_skyline_s: bool,
    #[serde(default)] pub bdmm_skyline_mig: bool,
    #[serde(default)] pub bdmm_sample_origin_freq: bool,
    #[serde(default)] pub bdmm_slide_sigma: f64,
    #[serde(default)] pub bdmm_mig_sigma: f64,
    #[serde(default)] pub bdmm_origin_freq_conc: f64,
    #[serde(default)] pub bdmm_leaf_types: Vec<(Node, i64)>,
    #[serde(default)] pub bdmm_re_weight: f64,
    #[serde(default)] pub bdmm_delta_weight: f64,
    #[serde(default)] pub bdmm_s_weight: f64,
    #[serde(default)] pub bdmm_mig_weight: f64,
    #[serde(default)] pub bdmm_origin_freq_weight: f64,
    // --- MASCO (structured coalescent; DETERMINISTIC sampleInitial — ne0/mig0 are passed pre-tiled from
    // main.rs, so the overlay forwards them verbatim as mascot_ne/mascot_migration; NO sample_initial_masco). ---
    #[serde(default)] pub masco_k: usize,
    #[serde(default)] pub masco_ne: Vec<f64>,         // L·K, pre-tiled (per-interval-per-deme) or vec![1;L·K]
    #[serde(default)] pub masco_migration: Vec<f64>,  // K(K−1) off-diagonal backward, or vec![0.1;nOff]
    #[serde(default)] pub masco_intervals: usize,
    #[serde(default)] pub masco_change_times: Vec<f64>,
    #[serde(default)] pub masco_leaf_demes: Vec<(Node, i64)>,
    #[serde(default)] pub masco_ne_hyper_rate: f64,
    #[serde(default)] pub masco_mig_prior_rate: f64,
    #[serde(default)] pub masco_nsub: usize,
    #[serde(default)] pub masco_ne_sigma: f64,
    #[serde(default)] pub masco_mig_sigma: f64,
    #[serde(default)] pub masco_ne_weight: f64,
    #[serde(default)] pub masco_mig_weight: f64,
    // --- SEIR-PhyDyn (structured-SIR coalescent; sample_initial_seir DRAWS + the valid-origin construction). ---
    #[serde(default)] pub seir_k: usize,
    #[serde(default)] pub seir_n: Vec<f64>,           // per-deme fixed population N_i (from --seir-phydyn-population)
    #[serde(default)] pub seir_leaf_demes: Vec<(Node, i64)>,
    #[serde(default)] pub seir_r0_log_mean: f64,
    #[serde(default)] pub seir_r0_log_sd: f64,
    #[serde(default)] pub seir_gamma_prior: f64,
    #[serde(default)] pub seir_origin_prior: f64,
    #[serde(default)] pub seir_mig_prior: f64,
    #[serde(default)] pub seir_sample_n: bool,
    #[serde(default)] pub seir_substeps: i64,
    #[serde(default)] pub seir_r0_weight: f64,
    #[serde(default)] pub seir_gamma_weight: f64,
    #[serde(default)] pub seir_origin_weight: f64,
    #[serde(default)] pub seir_mig_weight: f64,
    #[serde(default)] pub seir_n_weight: f64,
}

/// Build the tree-prior overlay for [`derive_mode2_wire`] from a `--yule`/`--birth-death`/… selector string
/// + its CLI params.  `""`/`"coalescent"` ⇒ Null (the default constant-coalescent common wire is used as-is).
/// ONE source of truth so the native binary (`main.rs`) and the wasm `engine_derive_mode2_wire` reference
/// produce byte-identical wires.  Each future tree prior adds an arm here (its flat Mode2Wire param block).
pub fn tree_prior_overlay(kind: &str, p: &TreePriorCliParams) -> serde_json::Value {
    match kind {
        "yule" => serde_json::json!({
            "tree_prior_kind": "yule",
            // sampled λ (yuleTerm): λ ~ Exp(yule_lambda_prior); the Gibbs move resamples it.  The placeholder
            // (the prior mean) is overwritten by sample_initial_yule_lambda — only the field's presence matters.
            "yule_lambda": 1.0 / p.yule_lambda_prior,
            "sample_yule_lambda": true,
            "yule_lambda_prior_rate": p.yule_lambda_prior,
            "yule_root_age_prior_rate": p.yule_root_prior,
            "w_yule_lambda_gibbs": p.yule_weight,
        }),
        "birth_death" => serde_json::json!({
            "tree_prior_kind": "birth_death",
            // sampled (d, ε) (birthDeathTerm): d ~ Exp(bd_diversification_prior), ε ~ Uniform(0,1).  The d/ε
            // placeholders (the term's initial defaults) are overwritten by sample_initial_bd — only presence matters.
            "bd_diversification": p.bd_initial_diversification, "bd_turnover": p.bd_initial_turnover, "sample_bd": true,
            "bd_diversification_prior_rate": p.bd_diversification_prior, "bd_rho": p.bd_rho,
            "bd_condition_on_survival": p.bd_condition_on_survival, "bd_root_age_prior_rate": p.bd_root_prior,
            "bd_slide_sigma": p.bd_slide_sigma,
            "w_bd_diversification_slide": p.bd_diversification_weight, "w_bd_turnover_slide": p.bd_turnover_weight,
        }),
        "growth_exp" => serde_json::json!({
            "tree_prior_kind": "growth_exp",
            // sampled (Ne0, g) (growthCoalescentExpTerm): 1/Ne0 ~ Exp(growth_ne_hyper_rate), g ~ Normal(0, growth_rate_sd).
            // The Ne0/g placeholders (the term's initial defaults) are overwritten by sample_initial_growth_exp.
            "growth_ne0": p.growth_initial_ne0, "growth_rate": p.growth_initial_rate, "sample_growth": true,
            "growth_ne_hyper_rate": p.growth_ne_hyper_rate, "growth_rate_sd": p.growth_rate_sd,
            "growth_slide_sigma": p.growth_slide_sigma,
            "w_growth_ne0_gibbs": p.growth_ne0_weight, "w_growth_rate_slide": p.growth_rate_weight,
        }),
        "growth_logistic" => serde_json::json!({
            "tree_prior_kind": "growth_logistic",
            // sampled (N0, K, g) (growthCoalescentLogisticTerm): 1/N0 ~ Exp(n0HyperRate), 1/K ~ Exp(kHyperRate),
            // g ~ Normal(0, growth_rate_sd).  The N0/K/g placeholders are overwritten by sample_initial_growth_logistic.
            "growth_n0": p.growth_initial_n0, "growth_k": p.growth_initial_k, "growth_rate": p.growth_initial_rate,
            "sample_growth": true,
            "growth_n0_hyper_rate": p.growth_n0_hyper_rate, "growth_k_hyper_rate": p.growth_k_hyper_rate,
            "growth_rate_sd": p.growth_rate_sd, "growth_slide_sigma": p.growth_slide_sigma,
            "w_growth_n0_slide": p.growth_n0_weight, "w_growth_k_slide": p.growth_k_weight, "w_growth_rate_slide": p.growth_rate_weight,
        }),
        "fbd" => serde_json::json!({
            "tree_prior_kind": "fbd",
            // FBD scores d,ε,ψ via its own density arm (sample_bd=false ⇒ the crBD TERM is NOT active), but the
            // crBD d/ε SLIDES move bd_diversification/bd_turnover (w_bd_*_slide>0).  initial d=1 / ε=0.5 / ψ=0.5 /
            // σ=0.3 are fbdTerm DEFAULTS (not CLI-exposed; registry passes only prior rates/ρ/removalProb + weights).
            "bd_diversification": 1.0, "bd_turnover": 0.5, "sample_bd": false,
            "bd_diversification_prior_rate": p.fbd_diversification_prior, "bd_rho": p.fbd_rho,
            "bd_condition_on_survival": false, "bd_root_age_prior_rate": p.fbd_root_prior, "bd_slide_sigma": 0.3,
            "w_bd_diversification_slide": p.fbd_diversification_weight, "w_bd_turnover_slide": p.fbd_turnover_weight,
            // ψ (serial sampling rate): drawn ψ ~ Exp(fbd_serial_rate_prior); condition_on_sampling=true (fbdTerm default).
            "fbd_serial_rate": p.fbd_initial_serial_rate, "sample_fbd": true,
            "fbd_serial_rate_prior_rate": p.fbd_serial_rate_prior, "fbd_condition_on_sampling": true,
            "w_fbd_serial_rate_slide": p.fbd_serial_rate_weight,
            // removal prob r (default 1 ⇒ fbd_log_density, no sampled ancestors); the SA-toggle weight (default 0).
            "fbd_removal_prob": p.fbd_removal_prob, "w_fbd_sa_toggle": p.fbd_sa_weight,
        }),
        "bdsky" => {
            // L = #intervals (explicit change-times ⇒ len+1; else --bdsky-intervals).  bdsky_re carries L
            // placeholders (so the engine reads L=bdsky_re.len()) — sample_initial_bdsky overwrites each with the
            // drawn LogNormal.  Default ρ=0 ⇒ serial epidemic (needs dated tips via --dates).
            let l = if p.bdsky_change_times.is_empty() { p.bdsky_intervals.max(1) } else { p.bdsky_change_times.len() + 1 };
            serde_json::json!({
                "tree_prior_kind": "bdsky",
                "bdsky_re": vec![p.bdsky_initial_re; l], "bdsky_delta": p.bdsky_initial_delta, "bdsky_s": p.bdsky_initial_s,
                "sample_bdsky": true, "bdsky_rho": p.bdsky_rho, "bdsky_condition_on_sampling": p.bdsky_condition_on_sampling,
                "bdsky_change_times": p.bdsky_change_times,
                "bdsky_re_log_mean": p.bdsky_re_log_mean, "bdsky_re_log_sd": p.bdsky_re_log_sd,
                "bdsky_delta_prior_rate": p.bdsky_delta_prior, "bdsky_root_age_prior_rate": p.bdsky_root_prior,
                "bdsky_slide_sigma": p.bdsky_slide_sigma,
                "w_bdsky_re_slide": p.bdsky_re_weight, "w_bdsky_delta_slide": p.bdsky_delta_weight, "w_bdsky_s_slide": p.bdsky_s_weight,
            })
        }
        "bdsir" => serde_json::json!({
            // BDSIR: R_e(t) pinned by a deterministic SIR RK4 solve; free scalars R_0, δ, s [, N].  bdsir_substeps
            // -1 ⇒ None ⇒ 20·L.  initial R_0=2/δ=1/s=0.5/conditionOnSampling=true are bdsirTerm defaults.
            "tree_prior_kind": "bdsir",
            "bdsir_r0": p.bdsir_initial_r0, "bdsir_delta": p.bdsir_initial_delta, "bdsir_s": p.bdsir_initial_s,
            "bdsir_n": p.bdsir_population, "sample_bdsir": true, "sample_bdsir_n": p.bdsir_sample_n,
            "bdsir_intervals": p.bdsir_intervals.max(1), "bdsir_rho": p.bdsir_rho, "bdsir_condition_on_sampling": true,
            "bdsir_substeps": -1,
            "bdsir_r0_log_mean": p.bdsir_r0_log_mean, "bdsir_r0_log_sd": p.bdsir_r0_log_sd,
            "bdsir_delta_prior_rate": p.bdsir_delta_prior,
            "bdsir_n_log_mean": p.bdsir_n_log_mean, "bdsir_n_log_sd": p.bdsir_n_log_sd,
            "bdsir_root_age_prior_rate": p.bdsir_root_prior, "bdsir_slide_sigma": p.bdsir_slide_sigma,
            "w_bdsir_r0_slide": p.bdsir_r0_weight, "w_bdsir_delta_slide": p.bdsir_delta_weight,
            "w_bdsir_s_slide": p.bdsir_s_weight, "w_bdsir_n_slide": if p.bdsir_sample_n { p.bdsir_n_weight } else { 0.0 },
        }),
        "phydyn" => serde_json::json!({
            // PhyDyn (SIR coalescent): Ne(t) PINNED by the SIR RK4; free scalars R_0, γ (pure recovery), origin
            // (SAMPLED, above the root) [, N].  R_0/γ/origin placeholders are overwritten by sample_initial_phydyn
            // (origin via the valid-by-construction growth-floor + bump).  substeps −1 ⇒ phydyn_substeps_for.
            "tree_prior_kind": "phydyn",
            "phydyn_r0": 2.5, "phydyn_gamma": 1.0, "phydyn_origin": 1.0, "phydyn_n": p.phydyn_population,
            "sample_phydyn": true, "sample_phydyn_n": p.phydyn_sample_n, "phydyn_substeps": p.phydyn_substeps,
            "phydyn_r0_log_mean": p.phydyn_r0_log_mean, "phydyn_r0_log_sd": p.phydyn_r0_log_sd,
            "phydyn_gamma_prior_rate": p.phydyn_gamma_prior, "phydyn_origin_prior_rate": p.phydyn_origin_prior,
            "phydyn_n_log_mean": p.phydyn_n_log_mean, "phydyn_n_log_sd": p.phydyn_n_log_sd,
            "phydyn_slide_sigma": p.phydyn_slide_sigma,
            "w_phydyn_r0_slide": p.phydyn_r0_weight, "w_phydyn_gamma_slide": p.phydyn_gamma_weight,
            "w_phydyn_origin_slide": p.phydyn_origin_weight,
            "w_phydyn_n_slide": if p.phydyn_sample_n { p.phydyn_n_weight } else { 0.0 },
        }),
        "epiinf" => serde_json::json!({
            // EpiInf: exact stochastic-epidemic density (v1 linear BD-sampling limit); origin = root age (NOT
            // sampled).  R_e/δ/s placeholders overwritten by sample_initial_epiinf.  substeps −1 ⇒ None ⇒ 100.
            "tree_prior_kind": "epiinf",
            "epiinf_re": p.epiinf_initial_re, "epiinf_delta": p.epiinf_initial_delta, "epiinf_s": p.epiinf_initial_s,
            "sample_epiinf": true, "epiinf_rho": p.epiinf_rho, "epiinf_condition_on_sampling": true,
            "epiinf_substeps": p.epiinf_substeps,
            "epiinf_re_log_mean": p.epiinf_re_log_mean, "epiinf_re_log_sd": p.epiinf_re_log_sd,
            "epiinf_delta_prior_rate": p.epiinf_delta_prior, "epiinf_root_age_prior_rate": p.epiinf_root_prior,
            "epiinf_slide_sigma": p.epiinf_slide_sigma,
            "w_epiinf_re_slide": p.epiinf_re_weight, "w_epiinf_delta_slide": p.epiinf_delta_weight, "w_epiinf_s_slide": p.epiinf_s_weight,
        }),
        "bdmm" => {
            // BDMM (structured, multi-type birth-death-migration): per-type R_e skyline + forward migration
            // [+ optional origin-freq].  L = #intervals (explicit change-times ⇒ len+1; else --bdmm-intervals).
            // Re/δ/s/mig/originFreq placeholders of the CORRECT length (so the engine reads L·K etc. before the
            // draw) — all overwritten by sample_initial_bdmm.  The per-leaf TYPE vector (bdmm_leaf_types) rides
            // IN the overlay ⇒ the field-by-field overlay-merge delivers it to the wire (no new wasm arg).
            let k = p.bdmm_k;
            let l = if p.bdmm_change_times.is_empty() { p.bdmm_intervals.max(1) } else { p.bdmm_change_times.len() + 1 };
            let n_off = k * (k - 1);
            let delta_len = if p.bdmm_skyline_delta { l } else { 1 };
            let s_len = if p.bdmm_skyline_s { l } else { 1 };
            let mig_len = if p.bdmm_skyline_mig { l * n_off } else { n_off };
            serde_json::json!({
                "tree_prior_kind": "bdmm",
                "sample_bdmm": true, "bdmm_k": k, "bdmm_intervals": l, "bdmm_change_times": p.bdmm_change_times,
                "bdmm_re": vec![1.0_f64; l * k], "bdmm_delta": vec![1.0_f64; delta_len], "bdmm_s": vec![0.5_f64; s_len],
                "bdmm_migration": vec![0.1_f64; mig_len],
                "bdmm_origin_freq": if p.bdmm_sample_origin_freq && k >= 2 { vec![1.0_f64 / k as f64; k] } else { Vec::<f64>::new() },
                "bdmm_rho": p.bdmm_rho, "bdmm_condition_on_sampling": true,
                "bdmm_re_log_mean": p.bdmm_re_log_mean, "bdmm_re_log_sd": p.bdmm_re_log_sd,
                "bdmm_delta_prior_rate": p.bdmm_delta_prior, "bdmm_mig_prior_rate": p.bdmm_mig_prior,
                "bdmm_root_age_prior_rate": p.bdmm_root_prior, "bdmm_origin_freq_alpha": p.bdmm_origin_freq_alpha,
                "bdmm_skyline_delta": p.bdmm_skyline_delta, "bdmm_skyline_s": p.bdmm_skyline_s, "bdmm_skyline_mig": p.bdmm_skyline_mig,
                "bdmm_slide_sigma": p.bdmm_slide_sigma, "bdmm_mig_sigma": p.bdmm_mig_sigma, "bdmm_origin_freq_conc": p.bdmm_origin_freq_conc,
                "sample_bdmm_origin_freq": p.bdmm_sample_origin_freq && k >= 2, "bdmm_leaf_types": p.bdmm_leaf_types,
                "w_bdmm_re_slide": p.bdmm_re_weight, "w_bdmm_delta_slide": p.bdmm_delta_weight, "w_bdmm_s_slide": p.bdmm_s_weight,
                "w_bdmm_mig_slide": p.bdmm_mig_weight, "w_bdmm_origin_freq_slide": p.bdmm_origin_freq_weight,
            })
        }
        "masco" => serde_json::json!({
            // MASCO (structured coalescent): per-deme Ne (constant or skyline) + BACKWARD migration.  The
            // sampleInitial is DETERMINISTIC (ne0/mig0 — no rng), so main.rs passes them PRE-TILED (length
            // L·K / nOff) in masco_ne/masco_migration and the overlay forwards them as the resident init
            // (parse_mode2_json seeds the slots directly; no draw).  The per-leaf deme vector rides in masco_leaf_demes.
            "tree_prior_kind": "masco",
            "mascot_k": p.masco_k, "mascot_ne": p.masco_ne, "mascot_migration": p.masco_migration,
            "mascot_intervals": p.masco_intervals.max(1), "mascot_change_times": p.masco_change_times,
            "mascot_leaf_demes": p.masco_leaf_demes,
            "mascot_ne_hyper_rate": p.masco_ne_hyper_rate, "mascot_mig_prior_rate": p.masco_mig_prior_rate,
            "mascot_nsub": p.masco_nsub, "mascot_ne_sigma": p.masco_ne_sigma, "mascot_mig_sigma": p.masco_mig_sigma,
            "w_mascot_ne_slide": p.masco_ne_weight, "w_mascot_mig_slide": p.masco_mig_weight,
        }),
        "seir" => {
            // SEIR-PhyDyn (structured-SIR coalescent): per-deme SIR-pinned Ne + backward migration.  R0/γ/origin/
            // mig placeholders overwritten by sample_initial_seir (the valid-origin construction).  seir_n = the
            // per-deme fixed population.  seir_n_log_mean=[] ⇒ parse fills ln(N_i) (the #99 per-deme fix).
            // substeps −1 ⇒ seir_sir_substeps; nsub=16, i0=1, initial σ=0.3, mig σ=0.4 = seirPhydynTerm defaults.
            let k = p.seir_k;
            let n_off = k * (k - 1);
            serde_json::json!({
                "tree_prior_kind": "seir",
                "sample_seir": true, "sample_seir_n": p.seir_sample_n, "seir_k": k,
                "seir_r0": vec![1.5_f64; k], "seir_gamma": 1.0, "seir_origin": 1.0,
                "seir_n": p.seir_n, "seir_migration": vec![0.1_f64; n_off], "seir_leaf_demes": p.seir_leaf_demes,
                "seir_i0": 1.0, "seir_substeps": p.seir_substeps, "seir_nsub": 16,
                "seir_r0_log_mean": p.seir_r0_log_mean, "seir_r0_log_sd": p.seir_r0_log_sd,
                "seir_gamma_prior_rate": p.seir_gamma_prior, "seir_origin_prior_rate": p.seir_origin_prior,
                "seir_mig_prior_rate": p.seir_mig_prior, "seir_n_log_mean": Vec::<f64>::new(), "seir_n_log_sd": 1.0,
                "seir_initial_sigma": 0.3, "seir_mig_sigma": 0.4,
                "w_seir_r0_slide": p.seir_r0_weight, "w_seir_gamma_slide": p.seir_gamma_weight,
                "w_seir_origin_slide": p.seir_origin_weight, "w_seir_mig_slide": p.seir_mig_weight, "w_seir_n_slide": p.seir_n_weight,
            })
        }
        _ => serde_json::Value::Null, // coalescent (default) — the common wire already carries fixed-Ne fields
    }
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/tree-mrca-monophyly.test.ts` + `monophyly.test.ts`.
//
// ✔ MEASURED 2026-12-01: `engine/timetree/state.rs` has **no `#[cfg(test)]` module at all**.
// `is_monophyletic_clade` and `pruned_leaf_set` have **ZERO test callers**, and `mrca_of`'s only two
// callers are production (`is_monophyletic_clade` itself and the dated dispatch).
//
// ⛔ These gate the F3.3 monophyly CONSTRAINT, and the constraint is applied through Extension I's
// candidate filter — which is DB-preserving only because the SAME predicate runs on the forward and
// reverse candidate sets. A predicate that was merely *usually* right would restrict the support
// asymmetrically, which is a wrong stationary law rather than a rejected proposal.
//
// ⚠ And the TS history here is a warning: `isMonophyletic` was written against a `Leaves(n, T, root)`
// that returned ALL the tree's leaves — a bug fixed when F3.3 shipped. The failure mode is a
// constraint that silently never binds.
// ============================================================================
#[cfg(test)]
mod tree_prior_slot_census {
    /// ⛔ EVERY `TreePriorKind` MUST CONTRIBUTE AT LEAST ONE SLOT.
    ///
    /// ★ The EXHAUSTIVENESS half needs no test: all three `SampledSlots` methods match on
    /// `tree_prior_kind` with no wildcard arm, so adding a 14th variant is a COMPILE ERROR in each
    /// of them — which is stronger than any census could be, and is the reason the match is written
    /// out rather than defaulted.
    ///
    /// ⚠ What the compiler CANNOT catch is an arm that compiles while declaring nothing — a new
    /// prior wired up with `=> &[]`, whose parameters would then be silently absent from every
    /// checkpoint.  ✔ The sibling census (`every_impl_declares_exactly_the_slots_it_emits`) cannot
    /// see it either: it asserts the body as a whole names SOME slot, which the three unconditional
    /// `tree.*` slots satisfy on their own.
    #[test]
    fn every_tree_prior_kind_declares_at_least_one_slot() {
        let src = include_str!("state.rs");
        let at = src.find("fn slot_names(&self)").expect("slot_names");
        let end = src[at..].find("fn sampled_slots").expect("sampled_slots") + at;
        let body = &src[at..end];
        let mut seen = 0usize;
        let mut from = 0usize;
        while let Some(i) = body[from..].find("TreePriorKind::") {
            let at2 = from + i + "TreePriorKind::".len();
            let variant: String =
                body[at2..].chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
            from = at2 + variant.len();
            // only the match ARMS of the prior dispatch, not the `matches!` guards below it
            let rest = &body[from..];
            let Some(arrow) = rest.find("=> &[") else { continue };
            if rest[..arrow].trim() != "" {
                continue;
            }
            let close = rest[arrow..].find(']').expect("arm close") + arrow;
            let names = rest[arrow..close].matches('"').count() / 2;
            assert!(
                names >= 1,
                "TreePriorKind::{variant} declares NO slot.  Its parameters would be absent from \
                 every checkpoint and the resume would silently reset them."
            );
            seen += 1;
        }
        assert_eq!(
            seen, 13,
            "the scraper found {seen} prior arm(s), expected 13 — it is broken, not the code"
        );
    }
}

#[cfg(test)]
mod monophyly_tests {
    use super::*;

    /// `((0,1)5, (2,3)6)7` with leaf 4 hanging off 7 — a 5-leaf tree with two real clades.
    fn tree5() -> (Tree, Directed) {
        let mut t = Tree::default();
        for (a, b) in [(0u32, 5u32), (1, 5), (2, 6), (3, 6), (5, 7), (6, 7), (4, 7)] {
            t.insert(make_branch_key(a, b));
        }
        let dir = directed_topology(&t, 7);
        (t, dir)
    }

    /// **The START-INDEPENDENCE the doc comment CLAIMS and nothing checked.**
    ///
    /// ⛔ `mrca_of` climbs from `taxa[0]`, and its doc asserts the result is start-independent — which
    /// is what makes it safe to feed a `Vec` whose order came from a hash set or a user's CLI string.
    /// If it were order-dependent, the same `--constraint` would resolve to different nodes on
    /// different runs: the ledger-reproducibility class.
    #[test]
    fn the_mrca_is_independent_of_which_taxon_the_climb_starts_from() {
        let (_t, dir) = tree5();
        for taxa in [vec![0u32, 1], vec![2, 3], vec![0, 1, 2, 3], vec![0, 1, 2, 3, 4], vec![0, 2]] {
            let want = mrca_of(&taxa, &dir);
            // Every rotation, and the reversal.
            for k in 0..taxa.len() {
                let mut rot = taxa.clone();
                rot.rotate_left(k);
                assert_eq!(mrca_of(&rot, &dir), want, "taxa {taxa:?}: rotation by {k} gave a different MRCA");
            }
            let mut rev = taxa.clone();
            rev.reverse();
            assert_eq!(mrca_of(&rev, &dir), want, "taxa {taxa:?}: reversal gave a different MRCA");
        }

        // The closed cases: a single taxon is its own MRCA; all leaves give the root.
        for leaf in 0u32..5 {
            assert_eq!(mrca_of(&[leaf], &dir), leaf, "the MRCA of one leaf is not itself");
        }
        assert_eq!(mrca_of(&[0, 1], &dir), 5, "the MRCA of the first cherry is not node 5");
        assert_eq!(mrca_of(&[2, 3], &dir), 6, "the MRCA of the second cherry is not node 6");
        assert_eq!(mrca_of(&[0, 2], &dir), 7, "the MRCA across the two cherries is not the root");
        assert_eq!(mrca_of(&[0, 1, 2, 3, 4], &dir), 7, "the MRCA of every leaf is not the root");
    }

    /// **`is_monophyletic_clade`: a clade is exactly its MRCA's leaf set.**
    ///
    /// ⛔ The NEGATIVE cases carry the content. "Is monophyletic" is trivially true for a predicate
    /// that always says yes — which is exactly what the TS `Leaves(n,T,root)` bug produced for the
    /// whole-tree case, and what a constraint that never binds looks like.
    #[test]
    fn a_clade_is_monophyletic_exactly_when_it_is_its_mrcas_full_leaf_set() {
        let (t, dir) = tree5();

        // TRUE: the two cherries, every singleton, and the whole leaf set.
        for taxa in [vec![0u32, 1], vec![2, 3], vec![0, 1, 2, 3, 4], vec![0], vec![4]] {
            assert!(is_monophyletic_clade(&taxa, &dir, &t), "{taxa:?} should be monophyletic");
        }

        // FALSE: a pair straddling the two cherries, a cherry plus an outsider, and a PROPER SUBSET of
        // a clade's leaves (whose MRCA pulls in the missing one).
        for taxa in [vec![0u32, 2], vec![0, 1, 4], vec![0, 1, 2], vec![2, 4], vec![0, 1, 2, 3]] {
            assert!(!is_monophyletic_clade(&taxa, &dir, &t), "{taxa:?} should NOT be monophyletic");
        }
        // ⛔ `[0,1,2,3]` is the subtle one: its MRCA is the ROOT, whose leaf set also contains 4.
        assert_eq!(mrca_of(&[0, 1, 2, 3], &dir), 7, "the four-taxon set's MRCA is not the root");

        // The empty set is monophyletic by convention (the early return) — pinned so a future edit
        // cannot change it silently, since an empty `--constraint` must not refuse every tree.
        assert!(is_monophyletic_clade(&[], &dir, &t), "the empty taxon set is not monophyletic");

        // ⛔ NON-VACUITY: the predicate must DISCRIMINATE — some sets true and some false above.
        //    Asserted as counts so neither branch can quietly become unreachable.
        let n_true = [vec![0u32, 1], vec![2, 3], vec![0]]
            .iter()
            .filter(|s| is_monophyletic_clade(s, &dir, &t))
            .count();
        let n_false = [vec![0u32, 2], vec![0, 1, 4]]
            .iter()
            .filter(|s| !is_monophyletic_clade(s, &dir, &t))
            .count();
        assert_eq!((n_true, n_false), (3, 2), "the predicate stopped discriminating");
    }

    /// **`pruned_leaf_set`: the leaves on `x`'s side once `(anc, x)` is cut.**
    ///
    /// ⛔ The Extension-I candidate filter asks "would this regraft keep the constrained clade
    /// together?", and this is how it learns what is being moved. Crossing back to the ancestor side
    /// would make the pruned set the WHOLE tree, and the filter would then accept everything — the
    /// same silently-never-binds failure as above.
    #[test]
    fn the_pruned_leaf_set_is_the_cut_sides_leaves_and_never_crosses_back() {
        let (t, _dir) = tree5();
        // Cutting (7,5) leaves {0,1} on node 5's side.
        let s = pruned_leaf_set(5, 7, &t);
        assert_eq!(s, [0u32, 1].into_iter().collect::<FxHashSet<_>>(), "cut (7,5) gave {s:?}");
        // Cutting (7,6) leaves {2,3}.
        assert_eq!(pruned_leaf_set(6, 7, &t), [2u32, 3].into_iter().collect::<FxHashSet<_>>());
        // Cutting (7,4) leaves the single leaf {4}.
        assert_eq!(pruned_leaf_set(4, 7, &t), [4u32].into_iter().collect::<FxHashSet<_>>());
        // ⛔ The OTHER side: cutting (5,7) — i.e. keeping the root's side — must give the complement.
        assert_eq!(
            pruned_leaf_set(7, 5, &t),
            [2u32, 3, 4].into_iter().collect::<FxHashSet<_>>(),
            "the complementary cut did not give the complementary leaves"
        );
        // ⛔ NON-VACUITY: the two sides must PARTITION the leaf set — no leaf in both, none lost.
        let a = pruned_leaf_set(5, 7, &t);
        let b = pruned_leaf_set(7, 5, &t);
        assert!(a.is_disjoint(&b), "the two sides of a cut share a leaf");
        assert_eq!(a.len() + b.len(), 5, "the two sides hold {} leaves, not 5", a.len() + b.len());
    }

    /// **The empty taxon set: TS THROWS (`/empty/`), Rust PANICS on `taxa[0]`.**
    ///
    /// ⚠ Recorded as a MEASURED difference rather than smoothed over. Both tiers refuse; the SHAPE
    /// differs (a named throw vs an index panic), and there is no value `mrca_of(&[])` could honestly
    /// return, so a guard would only move the refusal.
    ///
    /// ⛔ What actually keeps it off the CLI is an ARITY check one level up — `resolve`'s
    /// `if v.len() < 2 { die(too_few) }` in `bin/evolmoves/commands/mcmc.rs`, the guard Tranche 0's
    /// mechanism 5 added after a single-taxon `--calibrate` scored the density at the "MRCA" of a
    /// one-element set and FROZE the chain. ⇒ deleting that check does not merely re-open a frozen
    /// chain, it makes an empty `--calibrate` crash the binary.
    ///
    /// ⚠ `is_monophyletic_clade` short-circuits empty to `true` BEFORE calling `mrca_of`, so the
    /// panic is reachable only through a direct `mrca_of` call — which is what the two dated call
    /// sites do, after their own monophyly test.
    #[test]
    #[should_panic]
    fn the_mrca_of_an_empty_taxon_set_panics_and_the_cli_arity_check_is_what_prevents_it() {
        let (_t, dir) = tree5();
        // The guarded wrapper is fine with it; the bare primitive is not.
        assert!(is_monophyletic_clade(&[], &dir, &_t));
        let _ = mrca_of(&[], &dir);
    }

    /// `((1,2)5,(3,4)6)` rooted at 6 — the CONTRACTED tree, i.e. what is left once the subtree
    /// rooted at `x` has been pruned away.
    fn contracted4() -> Tree {
        let mut t = Tree::default();
        for (a, b) in [(1u32, 5u32), (2, 5), (5, 6), (3, 6), (4, 6)] {
            t.insert(make_branch_key(a, b));
        }
        t
    }

    /// **`graft_keeps_clades` — the Extension-I candidate filter, which had ZERO tests.**
    ///
    /// ⛔ This is the DB-critical one. The filter is applied to the forward AND reverse candidate sets
    /// (`engine/topology/moves.rs`), and the support-restriction lemma makes that DB-preserving **only
    /// because it is the SAME pure function of the invariant attachment on both sides**. A filter that
    /// accepted too much would not merely mix badly — it would let the chain leave the constrained
    /// space, and the "constraint" would be decoration.
    ///
    /// ⚠ The reverse error is just as bad and much quieter: a filter that accepted too LITTLE is still
    /// symmetric, so DB survives and the only symptom is a clade that can never be reached.
    #[test]
    fn grafting_preserves_a_clade_exactly_when_the_candidate_edge_reconstitutes_it() {
        let t = contracted4();
        let x = 0u32; // the pruned subtree's root, a super-leaf in the candidate tree
        let x_leaves: FxHashSet<Node> = [0u32].into_iter().collect();
        let clade = vec![vec![0u32, 1]];

        // TRUE: grafting onto leaf 1's own pendant edge makes {0,1} a cherry again.
        assert!(graft_keeps_clades(&t, 6, x, &x_leaves, 1, 5, &clade), "the reconstituting edge was rejected");

        // FALSE: every other edge leaves 2 (or more) inside {0,1}'s MRCA.
        for (l, n) in [(2u32, 5u32), (3, 6), (4, 6), (5, 6)] {
            assert!(
                !graft_keeps_clades(&t, 6, x, &x_leaves, l, n, &clade),
                "edge ({l},{n}) was accepted but does not reconstitute {{0,1}}"
            );
        }

        // The `C ⊆ X` branch: a clade wholly INSIDE the moved subtree travels with it, so EVERY
        // candidate edge is feasible.
        //
        // ⚠⚠ DECLARED NON-ASSERTION, MEASURED: deleting the `if all_in_x { continue }` short-circuit
        //    leaves all six tests GREEN, and that is not a gap in the fixture — the branch is
        //    SEMANTICALLY REDUNDANT. With `C ⊆ X` the collapse pushes nothing and then appends the
        //    super-leaf, so `collapsed == [x]`; `x` is attached to `cand` as a DEGREE-1 node, so a
        //    one-element clade over it is monophyletic unconditionally. (For `C` empty it degrades to
        //    `collapsed == []`, which the empty short-circuit also calls monophyletic.) ⇒ the branch
        //    buys a skipped `directed_topology` walk, not a different answer.
        //
        // ⛔ So what is pinned instead is the PREMISE that makes it redundant — `x` is a super-leaf of
        //    the candidate tree. If a future edit attached the pruned subtree by its internal structure
        //    rather than as a collapsed node, `collapsed == [x]` would stop being trivially a clade and
        //    the short-circuit would become load-bearing; this assertion is what fails first.
        let inside = vec![vec![0u32]];
        for (l, n) in [(1u32, 5u32), (2, 5), (3, 6), (4, 6), (5, 6)] {
            assert!(graft_keeps_clades(&t, 6, x, &x_leaves, l, n, &inside), "C ⊆ X was refused at ({l},{n})");
        }
        // The premise pin. ⚠ This REPLICATES the documented candidate-tree construction (split `(l,n)`
        // at a fresh `j`, attach `x`) — deliberately, because `cand` is local to the function and the
        // claim being pinned is about its SHAPE.
        {
            let mut cand = t.clone();
            let j = 11u32; // > every id in `t` and > x
            cand.remove(&make_branch_key(2, 5));
            cand.insert(make_branch_key(2, j));
            cand.insert(make_branch_key(j, 5));
            cand.insert(make_branch_key(j, x));
            assert_eq!(degree(x, &cand), 1, "x is no longer a super-leaf — the `all_in_x` branch is now load-bearing");
        }

        // No clades at all ⇒ unconstrained ⇒ every edge feasible (the early return).
        assert!(graft_keeps_clades(&t, 6, x, &x_leaves, 2, 5, &[]), "an unconstrained regraft was refused");

        // ⛔ NON-VACUITY: the filter must DISCRIMINATE on this fixture — exactly 1 of the 5 edges
        //    feasible for {0,1}, and all 5 for the inside-clade. A filter stuck at either constant
        //    passes one of these and fails the other.
        let feasible = [(1u32, 5u32), (2, 5), (3, 6), (4, 6), (5, 6)]
            .iter()
            .filter(|&&(l, n)| graft_keeps_clades(&t, 6, x, &x_leaves, l, n, &clade))
            .count();
        assert_eq!(feasible, 1, "{feasible} of 5 edges feasible for {{0,1}}, expected exactly 1");
    }

    /// **`X ⊂ C`: a clade STRADDLING the cut — the collapse step.**
    ///
    /// ⛔ The members of `C` that were pruned are replaced by the single super-leaf `x`. Measured on a
    /// two-leaf pruned subtree, because with a ONE-leaf subtree `x_leaves = {x}` and the collapse is
    /// the identity — the fixture could not tell a correct collapse from no collapse at all.
    #[test]
    fn a_clade_straddling_the_cut_collapses_its_pruned_members_to_the_super_leaf() {
        let t = contracted4();
        let x = 0u32;
        // The pruned subtree holds leaves 0 and 10 — so `x_leaves != {x}` and the collapse is observable.
        let x_leaves: FxHashSet<Node> = [0u32, 10].into_iter().collect();

        // {10,1} straddles: 10 is inside X, 1 is not ⇒ collapsed to [1, x].
        let straddle = vec![vec![10u32, 1]];
        assert!(graft_keeps_clades(&t, 6, x, &x_leaves, 1, 5, &straddle), "the straddling clade was refused at its reconstituting edge");
        assert!(!graft_keeps_clades(&t, 6, x, &x_leaves, 3, 6, &straddle), "the straddling clade was accepted at a non-reconstituting edge");

        // {0,10} is wholly inside X ⇒ feasible everywhere, even though neither member survives the
        // collapse (both map to x, leaving `collapsed` EMPTY — which `is_monophyletic_clade` would call
        // monophyletic for the wrong reason if the `all_in_x` short-circuit were removed).
        let both_inside = vec![vec![0u32, 10]];
        for (l, n) in [(1u32, 5u32), (3, 6), (5, 6)] {
            assert!(graft_keeps_clades(&t, 6, x, &x_leaves, l, n, &both_inside), "C ⊆ X refused at ({l},{n})");
        }
    }
}

// ============================================================================
// ★★ W12 port of the PURE-DENSITY half of `ts/__tests__/tip-dates.test.ts` (\secref{tipdateuncertainty}).
//
// `leaf_age_log_density` and `leaf_age_family_scale` had ZERO test callers.  The scale is what the
// axis-34 tip-date slide's proposal WIDTH is built from, and the density is the ADDITIVE prior term
// that makes an uncertain sampling date a random variable rather than a fixed age.
// ============================================================================
#[cfg(test)]
mod leaf_age_density_tests {
    use super::*;

    /// **The closed forms, pinned as numbers — and the support, pinned at the CLOSED endpoints.**
    ///
    /// ⛔ The endpoints are the content. The guard is `age < lo || age > hi`, so `[lo,hi]` is CLOSED;
    /// a `<=`/`>=` slip would make the two boundary ages −∞, and a slide that proposed exactly `lo`
    /// (reachable: the window is `±scale` from a point date that may itself be `lo`) would be rejected
    /// for being at a perfectly legal date. The chain would still run; the date's posterior would just
    /// never touch its own stated bounds.
    #[test]
    fn the_uniform_leaf_age_density_is_minus_log_width_on_a_closed_interval() {
        let u = LeafAgeFamily::Uniform { lo: 0.2, hi: 1.0 };
        let want = -(0.8f64).dln();
        for age in [0.2, 0.5, 0.999, 1.0] {
            assert_eq!(leaf_age_log_density(&u, age), want, "inside/at-boundary age {age}");
        }
        for age in [0.19999, 1.00001, -1.0, 0.0] {
            assert_eq!(leaf_age_log_density(&u, age), f64::NEG_INFINITY, "outside age {age} was finite");
        }
        // ⚠ Non-finite input: a slide that produced NaN must REFUSE, not score it. `NaN < lo` is false
        //    and so is `NaN > hi`, so without the explicit `is_finite` gate a NaN age would score as a
        //    perfectly ordinary interior point — the silent-wrong-answer shape.
        for age in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(leaf_age_log_density(&u, age), f64::NEG_INFINITY, "non-finite age {age} was finite");
        }
        // A degenerate or inverted interval has no density.
        assert_eq!(leaf_age_log_density(&LeafAgeFamily::Uniform { lo: 0.5, hi: 0.5 }, 0.5), f64::NEG_INFINITY);
        assert_eq!(leaf_age_log_density(&LeafAgeFamily::Uniform { lo: 1.0, hi: 0.2 }, 0.5), f64::NEG_INFINITY);
    }

    /// **The Gaussian, against its closed form — and the `sd ≤ 0` refusal.**
    #[test]
    fn the_normal_leaf_age_density_is_the_gaussian_log_pdf() {
        let n = LeafAgeFamily::Normal { mean: 0.5, sd: 0.3 };
        let log_2pi = (2.0 * std::f64::consts::PI).dln();
        for age in [0.5, 0.2, 0.8, -1.0, 3.0] {
            let z: f64 = (age - 0.5) / 0.3;
            let want = -0.5 * log_2pi - (0.3f64).dln() - 0.5 * z * z;
            assert!((leaf_age_log_density(&n, age) - want).abs() < 1e-15, "age {age}");
        }
        // ⛔ Unbounded support: unlike the uniform, NO finite age is refused. Pinned so a future edit
        //    cannot quietly add a cutoff and silently truncate a normal date prior.
        assert!(leaf_age_log_density(&n, 1e6).is_finite(), "a far-out age was refused");
        // The mode is at the mean, and the density is symmetric about it.
        let at_mean = leaf_age_log_density(&n, 0.5);
        assert!(at_mean > leaf_age_log_density(&n, 0.8), "the mean is not the mode");
        // ⚠ Symmetric to ~1 ULP, not BITWISE — and the asymmetry is in the INPUT, not the function:
        //   `0.2 - 0.5` is exactly −0.3 while `0.8 - 0.5` is 0.30000000000000004, so the two `z` values
        //   are not negatives of each other in f64. Pinning bits here would be pinning a decimal-literal
        //   artifact as if it were a property of the density.
        let (lo_d, hi_d) = (leaf_age_log_density(&n, 0.2), leaf_age_log_density(&n, 0.8));
        assert!((lo_d - hi_d).abs() < 1e-14, "not symmetric about the mean: {lo_d} vs {hi_d}");
        for sd in [0.0, -0.3] {
            assert_eq!(
                leaf_age_log_density(&LeafAgeFamily::Normal { mean: 0.5, sd }, 0.5),
                f64::NEG_INFINITY, "sd {sd} was accepted"
            );
        }
    }

    /// **The proposal-width bases: uniform HALF-width, normal 2σ.**
    ///
    /// ⚠ These two conventions are not interchangeable and neither is "the obvious one": a uniform's
    /// scale is HALF its width (so a full-window proposal is reachable in one step) while a normal's is
    /// TWICE its sd (≈95% of its mass). Getting either wrong changes only the MIXING, never the law —
    /// which is exactly why nothing else would ever notice.
    #[test]
    fn the_family_scales_are_the_uniform_half_width_and_two_sigma() {
        assert_eq!(leaf_age_family_scale(&LeafAgeFamily::Uniform { lo: 0.2, hi: 1.0 }), 0.4);
        assert_eq!(leaf_age_family_scale(&LeafAgeFamily::Normal { mean: 0.5, sd: 0.3 }), 0.6);
        // ⛔ The two must be DISTINGUISHABLE on a fixture where sd and half-width coincide — otherwise
        //    a test could pass with the two branches swapped.
        let w = leaf_age_family_scale(&LeafAgeFamily::Uniform { lo: 0.0, hi: 0.6 }); // half-width 0.3
        let g = leaf_age_family_scale(&LeafAgeFamily::Normal { mean: 0.0, sd: 0.3 }); // 2σ = 0.6
        assert_ne!(w, g, "the uniform and normal scale conventions are not distinguished");
    }
}

/// ★★ **The Mode-2 WIRE CONTRACT for hyperparameters: which fields a hand-built wire MUST set.**
///
/// ⛔⛔ **This census exists because the same defect bit THREE TIMES in one session**, twice in
/// production (`--clock-sd 0`; 25 unguarded `*_prior` rate flags) and once in a test wire
/// (`bdsir_r0_log_sd` omitted).  The shape is always the same: a rate or standard deviation whose
/// `#[serde(default)]` is **0.0** — which is not "off" but DEGENERATE.  The prior's log-density is
/// `−∞` at every state, so the chain takes ZERO accepts while the density itself is finite and the
/// run exits 0.
///
/// ✔ The PRODUCTION path is safe and that is what this test proves — but NOT via the function I
/// first reached for.  ⚠ `derive_mode2_wire` assigns NONE of these 34 fields; it builds the tree
/// state, and the hyperparameters arrive through **`tree_prior_overlay`**, which the CLI merges in
/// from its own flags.  My first version asserted the deriver and failed naming all 34, which is the
/// census correcting me rather than a defect.  The exposure is a HAND-BUILT wire — a cargo test, the
/// wasm boundary, an external embedder — and for those the contract was folklore.
///
/// ⛔ **Deliberately NOT "fix it by changing the defaults to 1.0".**  That would silently supply a
/// prior the caller never asked for, which trades a loud-ish failure (a frozen chain) for a quiet
/// wrong answer (a chain under an invented prior).  This repo's rule is to be loud rather than
/// silently different; making the contract CHECKED and discoverable is the proportionate move, and
/// the CLI — the surface a user actually touches — already REFUSES these by name
/// (`commands::mcmc::rate_guard_census`).
#[cfg(test)]
mod wire_hyperparameter_contract {
    /// Every `Mode2Wire` field whose name marks it as a rate or a standard deviation, scraped from
    /// this file's own source so the population cannot drift from the struct.
    fn hyperparameter_fields() -> Vec<String> {
        let src = include_str!("state.rs");
        let start = src.find("pub struct Mode2Wire").expect("Mode2Wire moved");
        let body = &src[start..];
        let end = body.find("\n}\n").expect("Mode2Wire has no end");
        let mut out: Vec<String> = Vec::new();
        for line in body[..end].lines() {
            let t = line.trim();
            let Some(rest) = t.strip_prefix("pub ") else { continue };
            let Some(name) = rest.split(':').next() else { continue };
            // `: f64` only — a Vec or bool cannot be a degenerate scalar rate.
            if !rest.contains(": f64") {
                continue;
            }
            if name.ends_with("_prior_rate") || name.ends_with("_hyper_rate") || name.ends_with("_log_sd")
                || name == "clock_log_sd" || name.ends_with("_rate_sd")
            {
                out.push(name.to_string());
            }
        }
        out.sort();
        out.dedup();
        out
    }

    /// ★ The production guarantee, as a CHECKED fact: **`tree_prior_overlay`** emits every one of
    /// them, so a CLI run never leaves one at the degenerate default.
    ///
    /// ⚠ The check is that the field NAME appears in the overlay builder — a source scrape, which is
    /// the only form available for a function emitting a per-kind JSON object.  It proves the field
    /// is not FORGOTTEN; it does not prove the emitted value is sensible, which is what the recovery
    /// gates and the CLI's own `rate_guard_census` are for.
    #[test]
    fn the_production_overlay_emits_every_hyperparameter() {
        let fields = hyperparameter_fields();
        // ⛔ NON-VACUITY: a broken scrape yields an empty set and the loop below asserts nothing.
        assert!(
            fields.len() >= 20,
            "only {} hyperparameter fields scraped from Mode2Wire — the scrape broke",
            fields.len()
        );
        let src = include_str!("state.rs");
        // ⚠ The contract has TWO sources and the census must read both: `tree_prior_overlay` emits
        //   the per-prior hyperparameters, while the CLOCK's `clock_log_sd` arrives through
        //   `derive_mode2_wire`, which takes it as a parameter.  ✔ Measured: pointing the census at
        //   either one alone fails — at the deriver it names all 34, at the overlay it names
        //   `clock_log_sd`.  The union is the real guarantee.
        let section = |needle: &str| -> &str {
            let d = src.find(needle).unwrap_or_else(|| panic!("{needle} moved"));
            let rest = &src[d..];
            let end = rest.find("\n}\n").map(|e| e + 3).unwrap_or(rest.len());
            &rest[..end]
        };
        let overlay = section("pub fn tree_prior_overlay");
        let deriver = section("pub fn derive_mode2_wire");

        let missing: Vec<&String> = fields
            .iter()
            .filter(|f| !overlay.contains(f.as_str()) && !deriver.contains(f.as_str()))
            .collect();
        assert!(
            missing.is_empty(),
            "neither tree_prior_overlay nor derive_mode2_wire sets {missing:?} — a CLI run would leave them at the serde \
             default 0.0, which is a DEGENERATE prior (log-density −∞ at every state) and a chain \
             that takes zero accepts while exiting 0"
        );
    }

    /// ⛔⛔ **The defect itself, pinned: a zero rate or sd IS degenerate.**  Without this the census
    /// above is a tidiness check — it says the fields are assigned, not why that matters.
    ///
    /// ✔ MEASURED: `lognormal_log_density(x, m, 0.0)` and an `Exp(0)` log-density are `−∞` for every
    /// finite `x`, so a target carrying one can never be left by any proposal.
    #[test]
    fn a_zero_rate_or_sd_makes_the_prior_degenerate() {
        for x in [0.1f64, 1.0, 7.5, 1e3] {
            assert_eq!(
                super::super::densities::lognormal_log_density(x, 0.0, 0.0),
                f64::NEG_INFINITY,
                "a zero lognormal sd is not refused at x={x} — then the frozen-chain diagnosis is wrong"
            );
            // Exp(rate) at rate 0: `ln(0) − 0·x` = −∞.
            assert_eq!(0.0f64.ln() - 0.0 * x, f64::NEG_INFINITY);
        }
        // ...and a POSITIVE sd is finite, so the pin above is about the zero and not about the function.
        assert!(super::super::densities::lognormal_log_density(1.0, 0.0, 0.5).is_finite());
    }
}

/// ★★ **W5-17 — `_stat_calibration_recovery.test.ts`: does the dated chain recover a node-age
/// calibration, and does the Heled-Drummond correction actually correct?**
///
/// A node-age calibration composed NAIVELY with a tree prior double-counts: the induced marginal on
/// the calibrated node is the PRODUCT of the user's density and the tree prior's own marginal, not
/// the user's density.  `--calibrate-correction` subtracts that marginal, so the calibration becomes
/// the only prior there.
///
/// ★ **The cell is two gates in one, and the pairing is the point.**  With the correction ON the
/// reference is CLOSED FORM — the lognormal itself — and with it OFF the reference is a quadrature
/// of the PRODUCT.  Either alone could be satisfied by a chain that ignored the toggle; together
/// they pin that the toggle does what it says.
#[cfg(test)]
mod calibration_recovery_tests {
    use super::*;
    use crate::engine::{run_mcmc_native, NativeRunConfig};
    use crate::stat_harness::{assert_recovers, assert_reference_is_usable, assert_sample_is_live,
                              grid_reference, GridRef};

    const LOG_MEAN: f64 = 0.0;
    const LOG_SD: f64 = 0.5;
    const NE: f64 = 1.0;
    const N_LEAVES: u32 = 3;
    const ROOT: u32 = 4;

    /// A 3-taxon CONTEMPORANEOUS dated fixture: `((0,1)3,2)4`, tips at age 0.
    ///
    /// ⛔ EMPTY sequences with `beta_power = 0`: this is a PRIOR-ONLY recovery, so the likelihood
    /// must contribute nothing.  ⚠ Empty sequences alone are not enough — TKF92 still scores the
    /// empty→empty alignment — which is why the tempering is what does the work.
    fn data() -> HistoryData {
        let edges: Vec<[u32; 2]> = vec![[0, 3], [1, 3], [2, 4], [3, 4]];
        HistoryData {
            branch_length: vec![(0, 3, 0.5), (1, 3, 0.5), (2, 4, 1.0), (3, 4, 0.5)],
            seq_len: (0..5).map(|k| (k, 0usize)).collect(),
            seqs: (0..3).map(|k| (k, Vec::new())).collect(),
            pairwise: edges.iter().map(|&[a, b]| PairwiseData { lo: a, hi: b, pairs: Vec::new() }).collect(),
            edges,
        }
    }

    fn lognormal_calibration(age: f64) -> f64 {
        calibration_log_density(age, 0.0, &CalibrationFamily::Lognormal { log_mean: LOG_MEAN, log_sd: LOG_SD })
    }

    fn mode2(hd: bool) -> String {
        format!(
            r#"{{"root":{ROOT},"tree_prior_kind":"coalescent",
               "node_times":[[0,0.0],[1,0.0],[2,0.0],[3,0.5],[4,1.0]],
               "clock_rates":[[0,3,1.0],[1,3,1.0],[2,4,1.0],[3,4,1.0]],
               "ne":{NE},"sample_ne":false,"ne_hyper_rate":1.0,
               "clock_log_mean":0.0,"clock_log_sd":0.5,
               "w_node_height":1.0,"w_times_scaling":1.0,"w_root_height":1.0,
               "w_up_down":0.0,"w_ne_gibbs":0.0,
               "time_log_scale_bound":0.4,"ud_log_scale_bound":0.3,
               "calibration_specs":[{{"taxa":[0,1,2],"kind":"lognormal",
                 "log_mean":{LOG_MEAN},"log_sd":{LOG_SD},
                 "hd_correction":{hd},"is_root":true}}]}}"#
        )
    }

    fn run(hd: bool, seed: u32) -> Vec<f64> {
        let mut c = NativeRunConfig { ..Default::default() };
        c.lambda = 0.05;
        c.mu = 0.06;
        c.r = 0.4;
        c.seed = seed;
        c.n = 300_000;
        c.scale_bound = 0.3;
        c.max_internal_seq_len_ratio = 2.0;
        c.band_width = f64::INFINITY;
        c.max_seq_length = f64::INFINITY;
        c.max_branch_length = f64::INFINITY;
        c.slide_reach = f64::INFINITY;
        c.bmtr_reach = f64::INFINITY;
        c.beta_power = 0.0;
        // ⛔ β=0 removes the SUBSTITUTION half ONLY (it is the sub temperature since
        //    2026-12-16).  TKF92 still scores the empty→empty alignment per branch, and that score
        //    depends on the BRANCH LENGTH — i.e. on the ages/rates this cell recovers — so the
        //    indel model must be switched off EXPLICITLY for the chain to be prior-only.
        c.indel_off = true;
        c.temperature_sub = 1.0;
        c.temperature_indel = 1.0;
        c.subtree_expansion_prob = 0.5;
        c.reattach_attach_beta = 0.1;
        c.record_trace = true;
        c.thinning = 30;
        c.mode2_json = mode2(hd);
        let pi = vec![0.25; 4];
        let mut q = vec![0.0f64; 16];
        for i in 0..4 {
            for j in 0..4 {
                q[i * 4 + j] = if i == j { -1.0 } else { 1.0 / 3.0 };
            }
        }
        let out = run_mcmc_native(&data(), &q, &pi, c);
        let accepted = out.trace.iter().filter(|r| r.accepted).count();
        let ages: Vec<f64> = out
            .sampled_node_times
            .iter()
            .map(|row| row.iter().find(|(n, _)| *n == ROOT).expect("no root age traced").1)
            .collect();
        assert_sample_is_live("root age", &ages, accepted, 5_000);
        ages
    }

    /// With the correction ON the root-age marginal IS the calibration density, so the reference is
    /// the lognormal's own closed form — no quadrature, no mesh, nothing to get wrong.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_corrected_calibration_recovers_its_own_lognormal() {
        let s2 = LOG_SD * LOG_SD;
        let mean = (s2 / 2.0).exp();
        let sd = (((s2).exp() - 1.0) * (s2).exp()).sqrt();
        // ⚠ The quartiles of a lognormal are `exp(μ + σ·z_p)` — NOT the exponential of the normal's
        //   quartiles scaled any other way; z_{0.25} = −0.6744897501960817.
        let z25 = -0.674_489_750_196_081_7f64;
        let r = GridRef {
            mean,
            sd,
            q25: (LOG_MEAN + LOG_SD * z25).exp(),
            q50: LOG_MEAN.exp(),
            q75: (LOG_MEAN - LOG_SD * z25).exp(),
            tail: 0.0,
        };
        let ages = run(true, 20261211);
        assert_recovers("corrected root age", &ages, &r, 0.15, 0.25);
    }

    /// With the correction OFF the marginal is the PRODUCT of the calibration and the coalescent's
    /// own root-age marginal, and the reference is a quadrature of exactly that.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_naive_calibration_recovers_the_double_counted_product() {
        let r = grid_reference(1e-3, 20.0, 8000, |t| {
            lognormal_calibration(t) + coalescent_root_age_marginal_log_density(N_LEAVES, NE, t)
        });
        assert_reference_is_usable("naive root age", &r, 0.01);
        // ⛔ NON-VACUITY, and it is what makes the pair a test of the TOGGLE rather than of two
        //    unrelated chains: the product must differ MATERIALLY from the lognormal the corrected
        //    run targets.  If it did not, both cells would pass with the correction wired to
        //    nothing.
        let lognormal_mean = (LOG_SD * LOG_SD / 2.0).exp();
        assert!(
            (r.mean - lognormal_mean).abs() > 0.1,
            "the double-counted product (mean {:.4}) is indistinguishable from the calibration alone \
             (mean {lognormal_mean:.4}) — the correction would have nothing to correct",
            r.mean
        );
        let ages = run(false, 20261212);
        assert_recovers("naive root age", &ages, &r, 0.15, 0.25);
    }
}

/// ★★ **W5-31 — `_stat_timetree_mode2_recovery`: the FULL composed dated target, against an
/// ANALYTIC prior mean.**
///
/// Every other Mode-2 cell in this estate isolates one density or one mover.  This one runs the
/// whole composition — the TKF92 data likelihood over DERIVED branch lengths `B_n = ρ_n · dur_n`,
/// the constant-Ne coalescent, the UCLN clock, all four node-time movers, both clock-rate movers,
/// and `alignSubtree` on top — and asks whether the posterior total tree length lands where the
/// prior says it should.
///
/// # The reference, and why it is legitimate
///
/// `E[Σ_n B_n] = E[ρ] · E[Σ_n dur_n] = e^{σ²/2} · 2·Ne·H_{N−1}`.  The two factors are independent
/// by construction (UCLN rates are drawn i.i.d. of the coalescent times), `E[ρ]` is the lognormal
/// mean, and `E[Σ dur]` is the classical coalescent expectation — the sum over `k = N..2` of the
/// `k` lineages alive for an `Exp(C(k,2)/Ne)` waiting time, `Σ_k k·2Ne/(k(k−1)) = 2Ne·H_{N−1}`.
///
/// ⚠ **It is a PRIOR mean, so it is only a valid target because the data are weakly informative.**
/// That is a property of the fixture and it is asserted rather than assumed: the alignment is
/// short and the substitution process nearly flat, so the likelihood cannot pull the total tree
/// length far from the prior.  ⛔ On informative data this reference would be WRONG and a correct
/// sampler would fail it — which is exactly why the tolerance is loose (25%) and the cell carries
/// a spread assertion rather than pretending to pin a number.
#[cfg(test)]
mod mode2_recovery_tests {
    use super::*;
    use crate::engine::{run_mcmc_native, HistoryData, NativeRunConfig, PairwiseData};
    use crate::numerics::rng::MersenneTwister;

    const A: usize = 4;
    const NE: f64 = 1.0;
    const CLOCK_LOG_SD: f64 = 0.5;
    /// λ/μ/r chosen so the TKF92 equilibrium length `(λ/(μ−λ))/(1−r)` is ≈ 120 columns.
    const LAMBDA: f64 = 0.010;
    const MU: f64 = 0.0101667;
    const R: f64 = 0.5;

    /// `2·Ne·H_{N−1}` — the expected total coalescent DURATION over the 4-leaf tree.
    fn expected_total_duration(n: usize) -> f64 {
        let h: f64 = (1..n).map(|k| 1.0 / k as f64).sum();
        2.0 * NE * h
    }

    /// The analytic prior mean of the total tree LENGTH.
    fn expected_total_length(n: usize) -> f64 {
        (CLOCK_LOG_SD * CLOCK_LOG_SD / 2.0).exp() * expected_total_duration(n)
    }

    /// Edges of `((0,1)4,(2,3)5)6`, in the order the wire and the history both use.
    const EDGES: [[u32; 2]; 6] = [[0, 4], [1, 4], [2, 5], [3, 5], [4, 6], [5, 6]];

    /// One draw from the coalescent: cumulative node ages for the two cherries and the root.
    fn draw_node_times(rng: &mut MersenneTwister) -> [f64; 3] {
        let mut t = 0.0;
        let mut out = [0.0f64; 3];
        // k = 4, 3, 2 — each an `Exp(C(k,2)/Ne)` waiting time.
        for (i, k) in [4usize, 3, 2].iter().enumerate() {
            let rate = (k * (k - 1)) as f64 / 2.0 / NE;
            t += -rng.random().ln() / rate;
            out[i] = t;
        }
        out
    }

    fn standard_normal_from(rng: &mut MersenneTwister) -> f64 {
        crate::engine::standard_normal(&mut || rng.random())
    }

    /// ⚠ NOT `#[ignore]`d — and that was the TIER CENSUS's call, not mine.  I declared it in the
    /// stat tier out of habit (every other W5 cell is there) and
    /// `the_stat_tier_budget_is_stated_and_non_trivial` refused it: at **2.43 s** the cell is below
    /// the 3 s fast-lane budget, so it belongs where it actually runs per-PR.
    #[test]
    fn the_composed_dated_target_recovers_its_analytic_prior_mean() {
        let want = expected_total_length(4);

        // ── The TRUTH draw: coalescent times, UCLN rates, derived branch lengths. ──
        let mut rng = MersenneTwister::new(20_270_401);
        let times = draw_node_times(&mut rng);
        let node_time = |n: u32| -> f64 {
            match n {
                4 => times[0],
                5 => times[1],
                6 => times[2],
                _ => 0.0,
            }
        };
        let rates: Vec<f64> = (0..6).map(|_| (CLOCK_LOG_SD * standard_normal_from(&mut rng)).exp()).collect();
        let bl: Vec<f64> = EDGES
            .iter()
            .zip(&rates)
            .map(|(e, rho)| rho * (node_time(e[1]) - node_time(e[0])))
            .collect();
        assert!(bl.iter().all(|&b| b > 0.0), "a derived branch length is non-positive: {bl:?}");

        // ── The DATA: forward-simulated at those lengths. ──
        // ⚠ Nearly-flat substitution (every off-diagonal equal) is what keeps the likelihood weakly
        //   informative about the total tree length, which is the reference's precondition.
        let mut q = vec![0.0f64; A * A];
        for i in 0..A {
            for j in 0..A {
                q[i * A + j] = if i == j { -0.3 } else { 0.1 };
            }
        }
        let pi = vec![0.25f64; A];
        let mut blmap: rustc_hash::FxHashMap<crate::tree::BranchKey, f64> = Default::default();
        for (e, b) in EDGES.iter().zip(&bl) {
            blmap.insert(crate::tree::make_branch_key(e[0], e[1]), *b);
        }
        let ordered: Vec<[crate::tree::Node; 2]> = EDGES.to_vec();
        let mut srng = MersenneTwister::new(777_001);
        // ⚠ `max_seq_length: None` ⇒ no rejection sampling, so `max_attempts` is unused and the
        //   call cannot fail — the capped form is used only because it is the documented port of
        //   the reference's `SimulateHistory`.
        let sim = crate::analysis::simulator::simulate_history_capped(
            &mut srng, &ordered, &blmap, 6, LAMBDA, MU, R, &q, &pi, None, 1,
        );

        // ⛔ NON-VACUITY of the FIXTURE: an EMPTY or near-empty simulation would make the likelihood
        //    carry nothing at all, and the cell would then be asserting that a chain sampling its
        //    PRIOR samples its prior — true but empty.
        //
        // ⚠ The floor is 40, not the ~480 the model's MEAN would suggest, and the gap is a measured
        //   property of TKF92 rather than a weak test: the root length is drawn once, from a
        //   high-variance law whose mean here is `(λ/(μ−λ))·1/(1−r) = 120` per sequence — ✔ this
        //   draw realises **98 residues in total across the four leaves**.  Fishing for a seed that
        //   hits the mean would be choosing the fixture to fit an arithmetic expectation; what the
        //   reference actually needs is WEAKLY informative data, which a short alignment supplies.
        let leaf_len: usize = (0..4).map(|n| sim.seq_len.iter().find(|(k, _)| *k == n).map(|(_, l)| *l).unwrap_or(0)).sum();
        assert!(
            leaf_len > 40,
            "the simulated leaves carry only {leaf_len} residues in total — the fixture is degenerate"
        );

        // ── The CHAIN: the whole dated composition, plus alignSubtree. ──
        let node_times_json: String = (0..7)
            .map(|n| format!("[{n},{:.17}]", node_time(n)))
            .collect::<Vec<_>>()
            .join(",");
        let clock_rates_json: String = EDGES
            .iter()
            .zip(&rates)
            .map(|(e, rho)| format!("[{},{},{:.17}]", e[0], e[1], rho))
            .collect::<Vec<_>>()
            .join(",");
        // ⛔ NO `//` comments inside this raw string: it is JSON, and a comment would make
        //    `parse_mode2_json` return None, silently DROPPING the entire dated configuration —
        //    the chain would then run as an ordinary free-branch-length run and the cell would be
        //    measuring the wrong thing with no error anywhere.
        let mode2 = format!(
            r#"{{"root":6,
                "node_times":[{node_times_json}],
                "clock_rates":[{clock_rates_json}],
                "ne":{NE},"sample_ne":false,"ne_hyper_rate":1.0,
                "clock_log_mean":0.0,"clock_log_sd":{CLOCK_LOG_SD},"ucln":true,
                "w_node_height":1.0,"w_times_scaling":1.0,"w_root_height":1.0,
                "w_up_down":1.0,"w_ne_gibbs":0.0,
                "clock_rate_log_scale_bound":0.3,
                "w_clock_rate_slide":1.0,"w_clock_rate_swap":1.0,
                "time_log_scale_bound":0.3,"ud_log_scale_bound":0.3}}"#
        );

        let mut c = NativeRunConfig { ..Default::default() };
        c.lambda = LAMBDA;
        c.mu = MU;
        c.r = R;
        c.seed = 20_270_402;
        c.n = 30_000;
        c.thinning = 10;
        c.burn_in = 5_000;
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
        c.w_align_subtree = 1.0;
        c.record_trace = true;
        c.mode2_json = mode2;

        // ⚠ The simulator already returns a `HistoryData`, so it is handed straight to the chain
        //   rather than re-wrapped: a hand-rebuilt copy is one more place for the fixture and the
        //   simulation to drift apart.
        let out = run_mcmc_native(&sim, &q, &pi, c);

        let tot = &out.thinned_total_tree_length;
        assert!(!tot.is_empty(), "the chain recorded no total-tree-length samples");
        let mean: f64 = tot.iter().sum::<f64>() / tot.len() as f64;
        let var: f64 = tot.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / tot.len() as f64;

        // ⛔ NON-VACUITY of the CHAIN, read off the acceptance census: BOTH the alignment mover and
        //    the dated term operators must PROPOSE and ACCEPT.  Without this the cell passes on a
        //    frozen chain sitting at its (prior-drawn) start — which is near the prior mean by
        //    construction, so it would agree with the reference for no reason at all.
        let als = out.acceptance.builtin.get("alignSubtree").copied().unwrap_or([0, 0]);
        let term = out.acceptance.term_operator;
        println!(
            "mode2 recovery: mean Σ B = {mean:.4} (var {var:.4}, {} draws) vs analytic prior mean {want:.4}; \
             alignSubtree {}/{}, termOperator {}/{}",
            tot.len(), als[0], als[1], term[0], term[1]
        );
        assert!(als[1] > 50 && als[0] > 0, "alignSubtree proposed {}/accepted {} — not exercised", als[1], als[0]);
        assert!(term[1] > 500 && term[0] > 0, "term operators proposed {}/accepted {} — not exercised", term[1], term[0]);
        assert!(var > 0.0, "the total tree length never moved — the dated movers are inert");

        let rel = (mean - want).abs() / want;
        // ⛔ 0.08, NOT the reference's 0.25 — and the difference is a measured one.  ✔ Baseline
        //    across three chain seeds reads `1.40% / 1.09% / 0.95%`, while DOUBLING the effective
        //    `Ne` inside `coalescent_log_density` moves the chain to **20.8%**.  At 0.25 this cell
        //    would have passed a coalescent whose population size was wrong by a FACTOR OF TWO.
        // ⚠ The perturbed chain lands at 5.02 rather than the doubled prior's 8.31 because the
        //   data are weakly — not un- — informative, which is the same property the reference
        //   depends on; the gate therefore reads the SHIFT, not the broken prior's own mean.
        assert!(
            rel < 0.08,
            "posterior mean total tree length {mean:.4} vs the analytic prior mean {want:.4} \
             (relative {rel:.3}) — the composed dated target is not sampling its own prior"
        );
    }
}
